"""iCaRL: sigmoid/BCE distillation and nearest-mean classification.

The historical Android CE+softmax-KD adaptation is retained only as an explicitly
named optional legacy_ce_kd mode; new formal configs default to standard BCE.
"""
import logging
import torch
from torch.nn import functional as F
from models.replay import Replay


class iCaRL(Replay):
    init_decay_default = 0.1

    def __init__(self, args):
        super().__init__(args)
        self.icarl_loss_mode = args.get("icarl_loss_mode", "bce")
        if self.icarl_loss_mode not in ("bce", "legacy_ce_kd"):
            raise ValueError("Unknown icarl_loss_mode")
        self.baseline_variant = "icarl_bce" if self.icarl_loss_mode == "bce" else "repository_icarl_ce_kd"
        self.primary_classifier = "nme"
        logging.info("iCaRL implementation: %s; report CNN and NME separately", self.baseline_variant)

    def after_task(self):
        self._old_network = self._network.copy().freeze()
        super().after_task()

    def _training_loss(self, inputs, targets):
        logits = self._network(inputs)["logits"]
        if self.icarl_loss_mode == "bce":
            expected = F.one_hot(targets, num_classes=self._total_classes).float()
            if self._old_network is not None:
                with torch.no_grad():
                    expected[:, :self._known_classes] = torch.sigmoid(self._old_network(inputs)["logits"])
            loss = F.binary_cross_entropy_with_logits(logits, expected)
            return logits, loss, {"bce":float(loss.detach())}
        ce = F.cross_entropy(logits, targets)
        kd = logits.sum() * 0
        if self._old_network is not None:
            with torch.no_grad():
                old = self._old_network(inputs)["logits"]
            kd = _KD_loss(logits[:, :self._known_classes], old, float(self.args.get("T", 2)))
        return logits, ce + kd, {"ce":float(ce.detach()), "kd":float(kd.detach())}


def _KD_loss(pred, soft, T):
    return -(torch.softmax(soft.detach()/T, dim=1) * torch.log_softmax(pred/T, dim=1)).sum(1).mean()
