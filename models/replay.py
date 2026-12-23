"""Replay baseline: fixed budget, configurable training, shared final evaluation."""
import logging
import time
import numpy as np
import torch
from torch import nn, optim
from torch.nn import functional as F
from models.base import BaseLearner
from utils.inc_net import IncrementalNet


class Replay(BaseLearner):
    init_decay_default = 0.01

    def __init__(self, args):
        super().__init__(args)
        self._network = IncrementalNet(args, False)

    def after_task(self):
        self._known_classes = self._total_classes
        logging.info("Exemplar size: %s", self.exemplar_size)

    def incremental_train(self, data_manager):
        self._cur_task += 1
        self._total_classes = self._known_classes + data_manager.get_task_size(self._cur_task)
        self._network.update_fc(self._total_classes)
        self._network.to(self._device)
        train = data_manager.get_dataset(np.arange(self._known_classes, self._total_classes),
                                        source="train", mode="train", appendent=self._get_memory())
        test = data_manager.get_dataset(np.arange(self._total_classes), source="test", mode="test")
        self.train_loader, self.test_loader = self._loader(train, True), self._loader(test)
        counts = np.bincount(train.labels, minlength=self._total_classes)
        logging.info("Training class support: %s", counts.tolist())
        if len(self._multiple_gpus) > 1:
            self._network = nn.DataParallel(self._network, self._multiple_gpus)
        self._train(self.train_loader, self.test_loader)
        self.build_rehearsal_memory(data_manager, self.samples_per_class)
        if isinstance(self._network, nn.DataParallel):
            self._network = self._network.module

    def _training_loss(self, inputs, targets):
        logits = self._network(inputs)["logits"]
        ce = F.cross_entropy(logits, targets)
        return logits, ce, {"ce": float(ce.detach())}

    def _train(self, train_loader, test_loader):
        initial = self._cur_task == 0
        epochs = int(self.args.get("init_epochs" if initial else "boosting_epochs", 100))
        if epochs < 1:
            raise ValueError("Training epochs must be positive")
        lr = float(self.args.get("init_lr" if initial else "lr", 0.01))
        wd = float(self.args.get("init_weight_decay" if initial else "weight_decay", 5e-4 if initial else 2e-4))
        milestones = self.args.get("init_milestones" if initial else "milestones", [40, 80])
        decay = float(self.args.get("init_lr_decay" if initial else "lr_decay", self.init_decay_default if initial else 0.01))
        optimizer = optim.SGD(self._network.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
        scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=decay)
        if self._old_network is not None:
            self._old_network.to(self._device).eval()
        for epoch in range(epochs):
            started = time.perf_counter()
            self._network.train()
            sums, correct, total = {}, 0, 0
            actual_lr = optimizer.param_groups[0]["lr"]
            for _, inputs, targets in train_loader:
                inputs, targets = inputs.to(self._device), targets.long().to(self._device)
                logits, loss, components = self._training_loss(inputs, targets)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                for key, value in dict(total=float(loss.detach()), **components).items():
                    sums[key] = sums.get(key, 0.0) + value * len(targets)
                correct += int((logits.argmax(1) == targets).sum())
                total += len(targets)
            scheduler.step()
            self._record_epoch("initial" if initial else "incremental", epoch+1, actual_lr,
                               {k:v/total for k,v in sums.items()}, train_accuracy=100*correct/total,
                               seconds=time.perf_counter()-started)
        # No test-driven stopping; trainer evaluates and saves the final model once/stage.
