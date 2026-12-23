"""KinDroid reference and controlled teacher/lambda/pruning ablations.

Reference: IB-Focal classification, class-ratio outer weighting, disjoint KD,
and no T^2 scaling. Final evaluation is owned by trainer.py; preprune uses
args['stage_callback'](learner, loader, 'preprune').
"""
import json
import logging
import math
import threading
import time
from contextlib import contextmanager
import numpy as np
import psutil
import torch
from torch import nn, optim
from torch.nn import functional as F
from torch.utils.data import DataLoader
import torch.nn.utils.prune as prune
from models.base import BaseLearner
from utils.inc_net import MTKDCILFNet
from utils.loss import IB_FocalLoss
from utils.gap_training import Tracker,restore_initial
from utils.view_cache import FixedViewCache as FrozenCache


class MTKDCILF(BaseLearner):
    def __init__(self, args):
        super().__init__(args)
        if len(self._multiple_gpus) != 1:
            raise ValueError('Use one device per run; parallelise independent runs.')
        self._network = MTKDCILFNet(args, False)
        self._basenet = None
        self._network_module_ptr = self._network
        self.oofc = str(args.get('oofc', 'ft')).lower()
        if self.oofc not in ('ft', 'az'):
            raise ValueError('oofc must be ft or az')
        self._init_classes = int(args['init_cls'])
        self._lambda_mode = str(args.get('lambda_mode', 'adaptive')).lower()
        self._lambda_fixed = float(args.get('lambda_fixed', 0.5))
        self._lambda_kappa = float(args.get('lambda_kappa', math.log(2)))
        if self._lambda_mode not in ('adaptive', 'fixed', 'exp'):
            raise ValueError('Only prespecified adaptive/fixed/exp schedules are supported')
        if not 0 <= self._lambda_fixed <= 1 or self._lambda_kappa < 0:
            raise ValueError('Invalid lambda parameter')
        self._teacher_mode = str(args.get('teacher_mode', 'both')).lower()
        if self._teacher_mode not in ('both', 'base_only', 'prev_only', 'none', 'prev_segmented'):
            raise ValueError('Unknown teacher_mode: ' + self._teacher_mode)
        self._kd_t2 = bool(args.get('kd_t2', False))
        if float(args.get('T', 2)) <= 0:
            raise ValueError('Temperature must be positive')
        self._ce_weight_mode = str(args.get('ce_weight_mode', 'class_ratio')).lower()
        self._clf_loss = str(args.get('clf_loss', 'ib_focal')).lower()
        if self._ce_weight_mode not in ('class_ratio', 'equal'):
            raise ValueError('Unknown ce_weight_mode')
        if self._clf_loss not in ('ib_focal', 'weighted_ce', 'ce'):
            raise ValueError('Unknown clf_loss')
        self._prune = bool(args.get('prune', True))
        self._prune_amount = float(args.get('prune_amount', 0.2))
        self._prune_epochs = int(args.get('prune_epochs', 80))
        self._prune_retrain = bool(args.get('prune_retrain', True))
        self._prune_scope = str(args.get('prune_scope', 'new')).lower()
        if not 0 <= self._prune_amount < 1 or self._prune_scope not in ('new', 'all'):
            raise ValueError('Invalid pruning specification')
        for key in ('init_epochs', 'boosting_epochs'):
            if int(args[key]) < 1:
                raise ValueError(key + ' must be positive')
        self._max_train_per_class = args.get('max_train_per_class')
        self.beta = 0.99
        self.lamda = None
        self.per_cls_weights = None
        self._lambda_trace = []
        self._phase_profiles = []
        self._epoch_records = []
        self._prune_records = []

    def after_task(self):
        self._known_classes = self._total_classes
        logging.info('Exemplar size: %d', self.exemplar_size)

    def incremental_train(self, data_manager):
        self.data_manager = data_manager
        self._cur_task += 1
        self._total_classes = self._known_classes + data_manager.get_task_size(self._cur_task)
        self._network.update_fc(self._total_classes)
        # Frozen old extractors and oldfc jointly implement the previous teacher.
        for convnet in self._network.convnets[:-1]:
            convnet.requires_grad_(False)
        if self._network.oldfc is not None:
            self._network.oldfc.requires_grad_(False)
        self._network.to(self._device)
        if self._basenet is not None:
            self._basenet.to(self._device).eval()
        # DataManager persists the allowed subset across training and rehearsal.
        cap = self._max_train_per_class if self._cur_task > 0 else None
        train_dataset = data_manager.get_dataset(
            np.arange(self._known_classes, self._total_classes), source='train',
            mode='train', appendent=self._get_memory(), max_per_class=cap)
        counts = np.bincount(np.asarray(train_dataset.labels, dtype=int), minlength=self._total_classes)
        if len(train_dataset) == 0 or (counts <= 0).any():
            raise ValueError('Every seen class must have training/replay support')
        self.cls_num_list = counts.tolist()
        weights = (1.0 - self.beta) / (1.0 - np.power(self.beta, counts))
        weights = weights / weights.sum() * len(weights)
        self.per_cls_weights = torch.as_tensor(weights, dtype=torch.float32, device=self._device)
        logging.info('Task %d classes %d..%d counts=%s imbalance=%.3f', self._cur_task,
                     self._known_classes, self._total_classes, self.cls_num_list,
                     float(counts.max() / counts.min()))
        loader_args = dict(batch_size=int(self.args['batch_size']),
                           num_workers=int(self.args.get('num_workers', 0)),
                           pin_memory=torch.device(self._device).type == 'cuda')
        self.train_loader = DataLoader(train_dataset, shuffle=True, **loader_args)
        test_dataset = data_manager.get_dataset(
            np.arange(self._total_classes), source='test', mode='test')
        self.test_loader = DataLoader(test_dataset, shuffle=False, **loader_args)
        assert self._prune_scope=='new' and self.args['gap_mode']=='new_only'
        assert self._teacher_mode in ('both','prev_segmented') and self._lambda_mode in ('adaptive','fixed')
        assert self.args['gap_selection'] in ('hard','random') and self._lambda_fixed==0.5
        assert self._clf_loss=='ib_focal' and self.args['finetune_new_weight']==1.0
        self._gap_cache = None
        if self._cur_task > 0:
            if self.args.get("engine_profile") == "augmentation":
                from utils.replay_aug import ReplayViews
                self._gap_cache = ReplayViews(self, self.train_loader)
            else:
                self._gap_cache = FrozenCache(self._network, self.train_loader, self.args['gap_cache'])
        try:
            self._train(self.train_loader, self.test_loader)
        finally:
            self._gap_cache=None
        with self._profile_phase('exemplar_construction'):
            self.build_rehearsal_memory(data_manager, self.samples_per_class)

    def train(self):
        self._network.train()
        self._network_module_ptr = self._network
        for convnet in self._network.convnets[:-1]:
            convnet.eval()
        if self._network.oldfc is not None:
            self._network.oldfc.eval()
        if self._basenet is not None:
            self._basenet.eval()

    def _train(self, train_loader, test_loader):
        initial = self._cur_task == 0
        lr = float(self.args['init_lr'] if initial else self.args['lr'])
        epochs = int(self.args['init_epochs'] if initial else self.args['boosting_epochs'])
        wd = float(self.args['init_weight_decay'] if initial else self.args['weight_decay'])
        optimizer = optim.SGD(filter(lambda p: p.requires_grad, self._network.parameters()),
                              lr=lr, momentum=0.9, weight_decay=wd)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        if not initial and self.oofc == 'az':
            with torch.no_grad():
                self._network.fc.weight[self._known_classes:, :self._network.out_dim].zero_()
        with self._profile_phase('initial_training' if initial else 'incremental_training'):
            if initial and self.args.get('gap_initial_ref'):
                restore_initial(self,train_loader,epochs)
            else:
                self._run_epochs(train_loader, optimizer, scheduler, epochs,
                                 'initial' if initial else 'incremental')
        if initial:
            if self._teacher_mode in ('both', 'prev_segmented'):
                with self._profile_phase('base_teacher_snapshot'):
                    self._basenet = self._network.copy().freeze()
            return
        callback = self.args.get('stage_callback')
        if callback is not None:
            callback(self, test_loader, 'preprune')
        # The fine-tune switch is independent of pruning, including P01.
        if (self._prune and self._prune_amount > 0) or (self._prune_retrain and self._prune_epochs > 0):
            with self._profile_phase('pruning_and_finetuning'):
                self._prune_network(train_loader, test_loader, optimizer, scheduler)

    def _run_epochs(self, loader, optimizer, scheduler, epochs, phase):
        for epoch in range(epochs):
            self.train()
            start = time.perf_counter()
            lr = float(optimizer.param_groups[0]['lr'])
            total_loss = clf_sum = kd_sum = 0.0
            correct = total = 0
            if phase == 'incremental':
                self.lamda = self._compute_lambda()
                if epoch == 0:
                    self._lambda_trace.append(dict(task=self._cur_task, value=self.lamda))
            track=Tracker(self,phase,epoch)
            for slot, inputs, targets in (self._gap_cache.batches(loader,phase,epoch) if self._gap_cache else loader):
                inputs = inputs.to(self._device, non_blocking=True)
                targets = targets.to(self._device, non_blocking=True)
                outputs = (self._gap_cache.forward(slot,inputs) if self._gap_cache else self._network(inputs))
                logits = outputs['logits']
                features = outputs['IB_features'].detach()
                loss_clf = self._clf_loss_fn(logits, targets, features)
                loss_kd = logits.sum() * 0.0
                if phase == 'incremental':
                    with torch.no_grad():
                        base_logits = (self._gap_cache.base_scores(self._basenet,outputs,inputs)
                                       if self._teacher_mode=='both' else None)
                    loss_kd = self._compute_kd_loss(logits, outputs['old_logits'].detach(), base_logits)
                    if self._ce_weight_mode == 'equal':
                        loss = loss_clf + loss_kd
                    else:
                        ratio = self._known_classes / self._total_classes
                        loss = (1.0 - ratio) * loss_clf + ratio * loss_kd
                elif phase=='finetune' and self.args['gap_mode']!='off':
                    base_logits=self._gap_cache.base_scores(self._basenet,outputs,inputs)
                    loss=track.add(self,outputs,targets,base_logits,loss_clf)
                else:
                    loss = loss_clf
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite loss at task %d %s epoch %d' %
                                             (self._cur_task, phase, epoch + 1))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if phase == 'incremental' and self.oofc == 'az':
                    self._network.fc.weight.grad[self._known_classes:, :self._network.out_dim].zero_()
                optimizer.step()
                total_loss += float(loss.detach())
                clf_sum += float(loss_clf.detach())
                kd_sum += float(loss_kd.detach())
                correct += int((logits.argmax(1) == targets).sum())
                total += len(targets)
            scheduler.step()
            rec = dict(task=self._cur_task, phase=phase, epoch=epoch + 1,
                       lr=lr, lr_next=float(optimizer.param_groups[0]['lr']),
                       lambda_value=self.lamda if phase == 'incremental' else None,
                       loss=total_loss / len(loader), class_loss=clf_sum / len(loader),
                       kd_loss=kd_sum / len(loader), train_accuracy=100 * correct / total,
                       seconds=time.perf_counter() - start)
            track.finish(rec,self.args)
            if self._gap_cache and self._gap_cache.use_views:
                rec['view_verified_cumulative']=self._gap_cache.verified
            if self._gap_cache and self.args.get("engine_profile") == "augmentation":
                rec['replay_aug'] = self._gap_cache.last
            self._epoch_records.append(rec)
            logging.info('EPOCH_METRICS %s', json.dumps(rec, allow_nan=False))

    def _compute_lambda(self):
        n = self._init_classes
        a = max(self._known_classes - n, 0)
        reference = n / (n + a)
        # For an empty or single-class previous-new segment, keep M0 behaviour.
        # a excludes current new classes: total-known is the WRONG quantity.
        if a <= 1 or self._lambda_mode == 'adaptive':
            return float(reference)
        if self._lambda_mode == 'fixed':
            return self._lambda_fixed
        return float(math.exp(-self._lambda_kappa * a / n))

    def _compute_kd_loss(self, logits, old_logits, base_logits):
        n, k = self._init_classes, self._known_classes
        T = float(self.args.get('T', 2))
        mode = self._teacher_mode
        if mode == 'none':
            return logits.sum() * 0.0
        if mode == 'base_only':
            return _KD_loss(logits[:, :n], base_logits, T, self._kd_t2)
        if mode == 'prev_only':
            return _KD_loss(logits[:, :k], old_logits[:, :k], T, self._kd_t2)
        teacher_base = old_logits[:, :n] if mode == 'prev_segmented' else base_logits
        kd_base = _KD_loss(logits[:, :n], teacher_base, T, self._kd_t2)
        kd_prev = _KD_loss(logits[:, n:k], old_logits[:, n:k], T, self._kd_t2)
        return self.lamda * kd_base + (1.0 - self.lamda) * kd_prev

    def _prune_network(self, train_loader, test_loader, optimizer, scheduler):
        target = self._network.convnets if self._prune_scope == 'all' else self._network.convnets[-1]
        targets = [(m, 'weight') for m in target.modules() if isinstance(m, nn.Conv2d)]
        amount = self._prune_amount if self._prune else 0.0
        before = self.count_nonzero_parameters(self._network)
        masked = amount > 0 and bool(targets)
        if amount > 0 and not targets:
            raise ValueError('Pruning requested but no convolutional weights found')
        if masked:
            prune.global_unstructured(targets, pruning_method=prune.L1Unstructured, amount=amount)
        try:
            if self._prune_retrain and self._prune_epochs > 0:
                # Preserve the reference momentum state, restart the zero LR.
                for group in optimizer.param_groups:
                    group['lr'] = group['initial_lr'] = float(self.args['lr'])
                scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self._prune_epochs)
                self._run_epochs(train_loader, optimizer, scheduler, self._prune_epochs, 'finetune')
        finally:
            # Removing masks before fine-tuning lets pruned positions regrow.
            if masked:
                for module, name in targets:
                    prune.remove(module, name)
        after = self.count_nonzero_parameters(self._network)
        total = sum(p.numel() for p in self._network.parameters())
        rec = dict(task=self._cur_task, scope=self._prune_scope, requested_amount=amount,
                   finetune_epochs=self._prune_epochs if self._prune_retrain else 0,
                   parameters_total=total, nonzero_before=before, nonzero_after=after,
                   all_parameter_sparsity=1 - after / max(total, 1),
                   conv_sparsity=self.count_sparsity(self._network, p=False) / 100)
        self._prune_records.append(rec)
        logging.info('PRUNING_METRICS %s', json.dumps(rec, allow_nan=False))

    def _clf_loss_fn(self, logits, targets, features=None):
        if self._clf_loss == 'ce':
            return F.cross_entropy(logits, targets)
        if self._clf_loss == 'weighted_ce':
            return F.cross_entropy(logits, targets, weight=self.per_cls_weights)
        return IB_FocalLoss(weight=self.per_cls_weights, alpha=1000, gamma=1).to(self._device)(
            logits, targets, features, self._total_classes)

    @contextmanager
    def _profile_phase(self, phase):
        device = torch.device(self._device)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        process = psutil.Process()
        stop = threading.Event()
        peak_rss = [0]
        def sample():
            while not stop.is_set():
                try:
                    rss = process.memory_info().rss
                    for child in process.children(recursive=True):
                        try:
                            rss += child.memory_info().rss
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            pass
                    peak_rss[0] = max(peak_rss[0], rss)
                except psutil.Error:
                    pass
                stop.wait(0.05)
        worker = threading.Thread(target=sample, daemon=True)
        worker.start()
        started = time.perf_counter()
        succeeded = False
        try:
            yield
            succeeded = True
        finally:
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            stop.set()
            worker.join(timeout=2)
            rec = dict(task=self._cur_task, phase=phase, seconds=time.perf_counter() - started,
                       cpu_rss_peak_bytes_including_children=peak_rss[0], completed=succeeded,
                       gpu_peak_allocated_bytes=(torch.cuda.max_memory_allocated(device)
                                                 if device.type == 'cuda' else 0),
                       gpu_peak_reserved_bytes=(torch.cuda.max_memory_reserved(device)
                                                if device.type == 'cuda' else 0))
            self._phase_profiles.append(rec)
            logging.info('PHASE_PROFILE %s', json.dumps(rec, allow_nan=False))

    @staticmethod
    def count_sparsity(model, p=True):
        weights = [m.weight for m in model.modules() if isinstance(m, nn.Conv2d)]
        total = sum(w.numel() for w in weights)
        nonzero = sum(int(torch.count_nonzero(w)) for w in weights)
        return 100 * (1 - nonzero / total) if total else 0.0

    @staticmethod
    def count_nonzero_parameters(model):
        return sum(int(torch.count_nonzero(p)) for p in model.parameters())


def _KD_loss(pred, soft, T, t2=False):
    """Teacher/student cross-entropy, normalised independently within the slice."""
    if pred.ndim != 2:
        raise ValueError('KD logits must be a matrix')
    if pred.size(1) == 0:
        return pred.sum() * 0.0
    if soft is None or pred.shape != soft.shape:
        raise ValueError('Teacher and student KD slices must have identical shape')
    if T <= 0:
        raise ValueError('KD temperature must be positive')
    teacher = F.softmax(soft.detach() / T, dim=1)
    student = F.log_softmax(pred / T, dim=1)
    loss = -(teacher * student).sum(1).mean()
    return loss * T * T if t2 else loss
