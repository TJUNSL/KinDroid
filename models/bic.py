"""BiC with persistent, never-trained content-group calibration holdouts.

Calibration images count against the same total retained-sample budget M.
A class lacking two permitted independent groups cannot supply a holdout;
in stages lacking full class coverage, bias correction is explicitly skipped.
"""
import json
import logging
import time
from pathlib import Path
import numpy as np
import torch
from torch import optim
from torch.nn import functional as F
from models.base import BaseLearner
from utils.inc_net import IncrementalNetWithBias


class BiC(BaseLearner):
    def __init__(self, args):
        super().__init__(args)
        self._network = IncrementalNetWithBias(args, False, bias_correction=True)
        self._calibration = {}  # label -> selected path; old holds never sampled from replay
        self.calibration_status = {}

    @property
    def calibration_size(self):
        return sum(map(len, self._calibration.values()))

    @property
    def samples_per_class(self):
        return (self._memory_size - self.calibration_size) // self._total_classes

    def after_task(self):
        self._old_network = self._network.copy().freeze()
        self._known_classes = self._total_classes
        logging.info("BiC retained slots: rehearsal=%d calibration=%d total=%d budget=%d",
                     self.exemplar_size, self.calibration_size,
                     self.exemplar_size + self.calibration_size, self._memory_size)

    def _reserve_calibration(self, dm):
        ratio = float(self.args.get("bic_val_ratio", 0.1))
        if not 0 <= ratio < 1:
            raise ValueError("bic_val_ratio must be in [0,1)")
        quota = int((self._memory_size // self._total_classes) * ratio)
        for label in range(self._known_classes):
            # Removed calibration items remain permanently excluded from training.
            self._calibration[label] = self._calibration[label][:quota]
        for label in range(self._known_classes, self._total_classes):
            data, targets, _ = dm.get_dataset(np.array([label]), source="train", mode="test", ret_data=True)
            groups = {}
            for path in data:
                canonical = str(Path(str(path)).resolve())
                meta = dm.sample_metadata[canonical]
                groups.setdefault(meta["group_id"], []).append(str(path))
            group_keys = sorted(groups)
            rng = np.random.RandomState(int(self.args.get("seed", 1993)) + 1009 * label)
            rng.shuffle(group_keys)
            count = min(quota, max(0, len(group_keys) - 1))
            selected_groups = group_keys[:count]
            self._calibration[label] = [sorted(groups[g])[0] for g in selected_groups]
            dm.exclude_training_groups(selected_groups)
        # Reserve calibration first, then shrink rehearsal BEFORE stage-1 fitting.
        quota_train = self.samples_per_class
        keep = np.concatenate([np.flatnonzero(self._targets_memory == c)[:quota_train]
                               for c in range(self._known_classes)]) if self._known_classes else np.array([],dtype=int)
        self._data_memory = self._data_memory[keep]
        self._targets_memory = self._targets_memory[keep]
        if self.exemplar_size + self.calibration_size > self._memory_size:
            raise RuntimeError("BiC retained data exceed M before fitting")
        support = {str(c):len(self._calibration.get(c,[])) for c in range(self._total_classes)}
        missing = [int(c) for c,n in support.items() if n == 0]
        self.calibration_status = dict(support=support, quota_per_class=quota,
                                      retained_slots=self.calibration_size,
                                      missing_classes=missing,
                                      enabled=self._cur_task > 0 and not missing,
                                      reason="initial_stage" if self._cur_task == 0 else
                                             ("missing_independent_class_holdout" if missing else "full_class_support"))
        logging.info("BIC_CALIBRATION %s", json.dumps(self.calibration_status))
        if self.args.get("run_dir"):
            folder = Path(self.args["run_dir"]) / ("task_%03d" % self._cur_task)
            folder.mkdir(parents=True,exist_ok=True)
            (folder/"bic_calibration.json").write_text(json.dumps(dict(status=self.calibration_status,
                holdouts=self._calibration), ensure_ascii=False, indent=2), encoding="utf-8")

    def incremental_train(self, data_manager):
        self._cur_task += 1
        self._total_classes = self._known_classes + data_manager.get_task_size(self._cur_task)
        self._network.update_fc(self._total_classes)
        self._network.to(self._device)
        self._reserve_calibration(data_manager)
        train = data_manager.get_dataset(np.arange(self._known_classes,self._total_classes),
                        source="train",mode="train",appendent=self._get_memory())
        test = data_manager.get_dataset(np.arange(self._total_classes),source="test",mode="test")
        self.train_loader, self.test_loader = self._loader(train,True), self._loader(test)
        self.lamda = self._known_classes / self._total_classes
        self._stage1_training(self.train_loader,self.test_loader)
        if self.calibration_status["enabled"]:
            # Equal examples per class for calibration; total retained budget still
            # counts every holdout, including temporarily unused surplus items.
            per_class = min(len(self._calibration[c]) for c in range(self._total_classes))
            paths, labels = [], []
            for label in range(self._total_classes):
                paths.extend(self._calibration[label][:per_class])
                labels.extend([label]*per_class)
            val = data_manager.make_dataset(np.array(paths),np.array(labels),mode="test",role="validation")
            self.val_loader = self._loader(val,True)
            self._stage2_bias_correction(self.val_loader,self.test_loader)
        else:
            logging.warning("BiC bias stage skipped: %s", self.calibration_status["reason"])
        self.build_rehearsal_memory(data_manager,self.samples_per_class)
        if self.exemplar_size + self.calibration_size > self._memory_size:
            raise RuntimeError("BiC retained data exceed total M")
        self._log_bias_params()

    def _stage1_training(self,train_loader,test_loader):
        for param in self._network.parameters():
            param.requires_grad_(True)
        for param in self._network.bias_layers.parameters():
            param.requires_grad_(False)
        initial = self._cur_task == 0
        epochs = int(self.args.get("init_epochs" if initial else "boosting_epochs",100))
        lr = float(self.args.get("init_lr" if initial else "lr",0.01))
        wd = float(self.args.get("init_weight_decay" if initial else "weight_decay",2e-4))
        optimizer = optim.SGD(filter(lambda p:p.requires_grad,self._network.parameters()),lr=lr,momentum=0.9,weight_decay=wd)
        scheduler = optim.lr_scheduler.MultiStepLR(optimizer,self.args.get("milestones",[40,80]),gamma=float(self.args.get("lr_decay",0.01)))
        if self._old_network is not None:
            self._old_network.to(self._device).eval()
        self._run(train_loader,optimizer,scheduler,"training",epochs)

    def _stage2_bias_correction(self,val_loader,test_loader):
        # Release configs use bias_epochs; retain the older bic_epochs override.
        epochs = self.args.get("bic_epochs", self.args.get("bias_epochs", 100))
        if isinstance(epochs, bool) or not isinstance(epochs, (int, np.integer)) or epochs < 1:
            raise ValueError("BiC bias epochs must be a positive integer; disable calibration via bic_val_ratio=0 instead")
        for param in self._network.parameters():
            param.requires_grad_(False)
        for param in self._network.bias_layers[-1].parameters():
            param.requires_grad_(True)
        lr = float(self.args.get("bic_lr",self.args.get("lr",0.01)))
        optimizer = optim.SGD(self._network.bias_layers[-1].parameters(),lr=lr,momentum=0.9,
                              weight_decay=float(self.args.get("bic_weight_decay",2e-4)))
        scheduler = optim.lr_scheduler.MultiStepLR(optimizer,self.args.get("bic_milestones",[40,80]),gamma=0.01)
        self._run(val_loader,optimizer,scheduler,"bias_correction",int(epochs))

    def _run(self,loader,optimizer,scheduler,stage,epochs):
        if epochs < 1:
            raise ValueError("BiC epochs must be positive; disable calibration via bic_val_ratio=0 instead")
        temperature = float(self.args.get("T",2))
        for epoch in range(epochs):
            started = time.perf_counter()
            # Calibration must not update BatchNorm or frozen feature representations.
            self._network.train(stage == "training")
            actual_lr = optimizer.param_groups[0]["lr"]
            sums, correct, total = {"total":0.0,"ce":0.0,"kd":0.0},0,0
            for _,inputs,targets in loader:
                inputs,targets=inputs.to(self._device),targets.long().to(self._device)
                logits=self._network(inputs)["logits"]
                ce=F.cross_entropy(logits,targets)  # raw logits, never softmax before CE
                kd=logits.sum()*0
                if stage == "training" and self._old_network is not None:
                    with torch.no_grad():
                        old=self._old_network(inputs)["logits"]
                    kd=-(F.softmax(old/temperature,dim=1)*F.log_softmax(logits[:,:self._known_classes]/temperature,dim=1)).sum(1).mean()
                    loss=self.lamda*kd+(1-self.lamda)*ce
                else:
                    loss=ce
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                for key,value in (("total",loss),("ce",ce),("kd",kd)):
                    sums[key]+=float(value.detach())*len(targets)
                correct+=int((logits.argmax(1)==targets).sum())
                total+=len(targets)
            scheduler.step()
            self._record_epoch(stage,epoch+1,actual_lr,{k:v/total for k,v in sums.items()},
                               train_accuracy=100*correct/total,seconds=time.perf_counter()-started)

    def _log_bias_params(self):
        logging.info("Bias parameters: %s",self._network.get_bias_params())
