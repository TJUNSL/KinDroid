"""Shared evaluation and fixed-total-budget rehearsal for the server release."""
import copy
import json
import logging
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from scipy.spatial.distance import cdist
from utils.toolkit import accuracy

EPSILON = 1e-8


class BaseLearner:
    def __init__(self, args):
        self.args = args
        self._cur_task = -1
        self._known_classes = self._total_classes = 0
        self._network = self._old_network = None
        self._data_memory = np.array([])
        self._targets_memory = np.array([], dtype=np.int64)
        self.topk = 5
        self._memory_size = int(args["memory_size"])
        self._memory_per_class = args.get("memory_per_class")
        self._fixed_memory = bool(args.get("fixed_memory", False))
        if self._fixed_memory:
            raise ValueError("Release protocol requires fixed_memory=false (fixed TOTAL budget).")
        if self._memory_size < 0:
            raise ValueError("memory_size must be non-negative")
        self._device = args["device"][0]
        self._multiple_gpus = args["device"]
        self._exemplar_log = []

    @property
    def exemplar_size(self):
        assert len(self._data_memory) == len(self._targets_memory)
        return len(self._targets_memory)

    @property
    def samples_per_class(self):
        assert self._total_classes > 0
        # A zero quota is explicit; never exceed M by silently allocating one/class.
        return self._memory_size // self._total_classes

    @property
    def feature_dim(self):
        net = self._network.module if isinstance(self._network, nn.DataParallel) else self._network
        return net.feature_dim

    def _loader(self, dataset, shuffle=False):
        return DataLoader(dataset, batch_size=int(self.args.get("batch_size", 128)),
                          shuffle=shuffle, num_workers=int(self.args.get("num_workers", 0)))

    def _record_epoch(self, phase, epoch, lr, losses, **metrics):
        row = dict(task=int(self._cur_task), phase=phase, epoch=int(epoch),
                   learning_rate=float(lr), losses=losses, **metrics)
        logging.info("EPOCH %s", json.dumps(row, ensure_ascii=False))
        if self.args.get("run_dir"):
            folder = Path(self.args["run_dir"]) / ("task_%03d" % self._cur_task)
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / "epochs.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def build_rehearsal_memory(self, data_manager, per_class):
        if self._fixed_memory:
            raise ValueError("Growing per-class memory is outside the release protocol")
        if int(per_class) < 0:
            raise ValueError("Negative memory quota")
        self._exemplar_log = []
        self._reduce_exemplar(data_manager, int(per_class))
        self._construct_exemplar(data_manager, int(per_class))
        if self.exemplar_size > self._memory_size:
            raise RuntimeError("Rehearsal exceeds total memory budget")
        self._write_exemplar_audit(data_manager)

    def _write_exemplar_audit(self, data_manager):
        metadata = getattr(data_manager, "sample_metadata", {})
        rows = []
        for i, (path, label) in enumerate(zip(self._data_memory, self._targets_memory)):
            meta = metadata.get(str(Path(str(path)).resolve()), {})
            rows.append(dict(slot=i, label=int(label), path=str(path),
                             sample_id=meta.get("sample_id"), group_id=meta.get("group_id")))
        self.exemplar_records = rows
        for label in range(self._total_classes):
            selected = [r for r in rows if r["label"] == label]
            unique = len({r["path"] for r in selected})
            logging.info("EXEMPLAR class=%s slots=%s unique_files=%s unique_groups=%s duplicates=%s",
                         label, len(selected), unique,
                         len({r["group_id"] or r["path"] for r in selected}), len(selected)-unique)
        if self.args.get("run_dir"):
            folder = Path(self.args["run_dir"]) / ("task_%03d" % self._cur_task)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "exemplar_construction.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    def save_checkpoint(self, filename):
        # CPU copies, not model.cpu(): saving must not silently move an active model.
        state = {k: v.detach().cpu() for k, v in self._network.state_dict().items()}
        torch.save(dict(tasks=self._cur_task, model_state_dict=state,
                        data_memory=self._data_memory, targets_memory=self._targets_memory),
                   "{}_{}.pkl".format(filename, self._cur_task))

    def after_task(self):
        pass

    def _evaluate(self, y_pred, y_true):
        if not len(y_true):
            raise ValueError("No independent test samples available at this stage")
        grouped = accuracy(y_pred[:, 0], y_true, self._known_classes)
        hit = (y_pred == np.asarray(y_true)[:, None]).any(axis=1)
        return {"grouped": grouped, "top1": grouped["total"],
                "top%d" % self.topk: float(np.around(100 * hit.mean(), 2))}

    def eval_task(self, save_conf=False):
        y_pred, y_true = self._eval_cnn(self.test_loader)
        cnn = self._evaluate(y_pred, y_true)
        nme = None
        means = getattr(self, "_class_means", None)
        if means is not None and np.isfinite(means).all():
            nme_pred, nme_true = self._eval_nme(self.test_loader, means)
            nme = self._evaluate(nme_pred, nme_true)
        if save_conf and self.args.get("run_dir"):
            folder = Path(self.args["run_dir"]) / ("task_%03d" % self._cur_task)
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder / "cnn_predictions.npz", predictions=y_pred, labels=y_true)
        return cnn, nme

    def _get_memory(self):
        return (self._data_memory, self._targets_memory) if self.exemplar_size else None

    @torch.no_grad()
    def _compute_accuracy(self, model, loader):
        model.eval()
        correct = total = 0
        for _, inputs, targets in loader:
            logits = model(inputs.to(self._device))["logits"]
            correct += int((logits.argmax(1).cpu() == targets).sum())
            total += len(targets)
        return float(100 * correct / total) if total else float("nan")

    @torch.no_grad()
    def _eval_cnn(self, loader):
        self._network.eval()
        predictions, labels = [], []
        for _, inputs, targets in loader:
            outputs = self._network(inputs.to(self._device))["logits"]
            predictions.append(outputs.topk(min(self.topk, outputs.shape[1]), dim=1).indices.cpu().numpy())
            labels.append(targets.cpu().numpy())
        if not labels:
            return np.empty((0, min(self.topk, self._total_classes)), dtype=int), np.array([], dtype=int)
        return np.concatenate(predictions), np.concatenate(labels)

    def _eval_nme(self, loader, class_means):
        vectors, labels = self._extract_vectors(loader)
        vectors = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + EPSILON)
        scores = cdist(vectors, class_means, "sqeuclidean")
        return np.argsort(scores, axis=1)[:, :self.topk], labels

    @torch.no_grad()
    def _extract_vectors(self, loader):
        self._network.eval()
        net = self._network.module if isinstance(self._network, nn.DataParallel) else self._network
        vectors, targets = [], []
        for _, inputs, labels in loader:
            vectors.append(net.extract_vector(inputs.to(self._device)).detach().cpu().numpy())
            targets.append(labels.numpy())
        if not targets:
            return np.empty((0, self.feature_dim)), np.array([], dtype=int)
        return np.concatenate(vectors), np.concatenate(targets)

    def _store_class(self, data_manager, data, targets, label, vectors=None):
        if not len(data):
            return
        self._data_memory = np.concatenate((self._data_memory, data)) if self.exemplar_size else np.asarray(data)
        self._targets_memory = np.concatenate((self._targets_memory, targets)).astype(np.int64)
        if vectors is None:
            dataset = data_manager.get_dataset([], source="train", mode="test", appendent=(data, targets))
            vectors, _ = self._extract_vectors(self._loader(dataset))
        vectors = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + EPSILON)
        mean = vectors.mean(axis=0)
        self._class_means[label] = mean / (np.linalg.norm(mean) + EPSILON)

    def _reduce_exemplar(self, data_manager, m):
        old_data, old_targets = self._data_memory.copy(), self._targets_memory.copy()
        self._data_memory, self._targets_memory = np.array([]), np.array([], dtype=np.int64)
        self._class_means = np.full((self._total_classes, self.feature_dim), np.nan)
        for label in range(self._known_classes):
            idx = np.flatnonzero(old_targets == label)[:m]
            self._store_class(data_manager, old_data[idx], old_targets[idx], label)

    def _exemplar_indices(self, vectors, class_mean, m, class_idx=0):
        n = len(vectors)
        m = min(int(m), n)
        strategy = str(self.args.get("exemplar_selection", "herding")).lower()
        if strategy == "random":
            seed = int(self.args.get("seed", 1993)) + 1009 * int(class_idx) + 100003 * self._cur_task
            return np.random.RandomState(seed % (2**32)).choice(n, m, replace=False).tolist()
        if strategy == "farthest":
            return np.argsort(-np.linalg.norm(vectors - class_mean, axis=1), kind="stable")[:m].tolist()
        if strategy != "herding":
            raise ValueError("Unknown exemplar_selection: " + strategy)
        pool, selected, vector_sum = np.arange(n), [], np.zeros(vectors.shape[1])
        for k in range(1, m + 1):
            distance = np.sum((class_mean - (vectors[pool] + vector_sum) / k) ** 2, axis=1)
            local = int(np.argmin(distance))
            chosen = int(pool[local])
            selected.append(chosen)
            vector_sum += vectors[chosen]
            pool = np.delete(pool, local)
        return selected

    def _padding_indices(self, n, m, vectors, class_mean, class_idx):
        mode = str(self.args.get("oversample", "none")).lower()
        if mode == "none" or n >= m:
            return []
        if mode in ("last", "source_last"):
            return [n - 1] * (m - n)
        if mode in ("uniform", "random"):
            seed = int(self.args.get("seed", 1993)) + 1009 * class_idx + 100003 * self._cur_task
            return np.random.RandomState(seed % (2**32)).choice(n, m - n, replace=True).tolist()
        if mode == "farthest":
            idx = int(np.argmax(np.linalg.norm(vectors - class_mean, axis=1)))
            return [idx] * (m - n)
        raise ValueError("Unknown oversample policy: " + mode)

    def _construct_exemplar(self, data_manager, m):
        if m == 0:
            logging.warning("No rehearsal allocated: total budget below seen class count")
            return
        for label in range(self._known_classes, self._total_classes):
            # DataManager already imposes persisted group-aware K limits and validation exclusions.
            data, targets, dataset = data_manager.get_dataset(
                np.array([label]), source="train", mode="test", ret_data=True)
            if not len(data):
                raise ValueError("No permitted training sample for class %d" % label)
            vectors, _ = self._extract_vectors(self._loader(dataset))
            vectors = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + EPSILON)
            mean = vectors.mean(axis=0)
            # Subsequent shrinking keeps the prefix. Preserve herding priority
            # even when every available exemplar fits into the current quota.
            if len(data) <= m and not getattr(self, "author_protocol", False):
                selected = list(range(len(data)))
            else:
                selected = self._exemplar_indices(vectors, mean, m, label)
            if self.args.get("oversample") == "group_balanced":
                from utils.replay_aug import group_padding
                padding = group_padding(data, data_manager.sample_metadata, m)
            else:
                padding = self._padding_indices(len(data), m, vectors, mean, label)
            used = selected + padding
            self._store_class(data_manager, data[used], np.full(len(used), label), label, vectors[used])
            self._exemplar_log.append(dict(cls=label, avail=len(data), kept=len(selected), dup=len(padding)))

    def _construct_exemplar_unified(self, data_manager, m):
        raise ValueError("fixed_memory=True is disabled in this release")
