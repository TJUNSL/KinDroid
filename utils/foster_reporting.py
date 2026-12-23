"""Versioned run lifecycle and evaluation from a single final prediction pass.

Scores are percentages. Macro averages use positive-support seen labels.
Unsupported output classes are never masked. Group weighting gives each
(true class, content group) equal mass. FPR means family one-vs-rest FPR.
"""
import contextlib
import csv
import hashlib
import json
import os
import platform
import random
import re
import socket
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
import psutil
import torch


from utils.run_identity import write_json, sha256, fingerprint, verify_complete, immutable_json_lock


def runtime_versions():
    """Actual loaded-library versions; hostnames/PIDs are audit metadata only."""
    import PIL
    import torchvision
    return {'python': platform.python_version(), 'torch': str(torch.__version__),
            'torchvision': str(torchvision.__version__), 'numpy': str(np.__version__),
            'pillow': str(PIL.__version__), 'cuda_runtime': torch.version.cuda,
            'cudnn': torch.backends.cudnn.version()}


@contextlib.contextmanager
def preserve_rng():
    py, np_state, cpu = random.getstate(), np.random.get_state(), torch.random.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(py)
        np.random.set_state(np_state)
        torch.random.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)


class ResourceMonitor:
    """GPU allocator peaks and sampled process-tree RSS (50 ms, not OS max RSS)."""
    def __init__(self, device):
        self.device = torch.device(device)
        self.stop = threading.Event()
        self.rss_peak = self.allocated_peak = self.reserved_peak = 0

    def sample(self):
        process = psutil.Process()
        try:
            rss = process.memory_info().rss
            for child in process.children(recursive=True):
                try:
                    rss += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            self.rss_peak = max(self.rss_peak, rss)
        except psutil.NoSuchProcess:
            pass
        if self.device.type == 'cuda':
            self.allocated_peak = max(self.allocated_peak, torch.cuda.max_memory_allocated(self.device))
            self.reserved_peak = max(self.reserved_peak, torch.cuda.max_memory_reserved(self.device))

    def _poll(self):
        while not self.stop.wait(0.05):
            self.sample()

    def __enter__(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        self.started = time.perf_counter()
        self.sample()
        self.thread = threading.Thread(target=self._poll, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        self.elapsed = time.perf_counter() - self.started
        self.stop.set()
        self.thread.join()
        self.sample()

    def result(self):
        return {'wall_seconds': self.elapsed, 'process_tree_rss_sampled_peak_bytes': self.rss_peak,
                'rss_sampling_interval_seconds': 0.05, 'cuda_peak_allocated_bytes': self.allocated_peak,
                'cuda_peak_reserved_bytes': self.reserved_peak}


def score_predictions(y, pred, nclasses, weights=None):
    y, pred = np.asarray(y, dtype=int), np.asarray(pred, dtype=int)
    if len(y) != len(pred):
        raise ValueError('Prediction/target count mismatch')
    cm = np.zeros((nclasses, nclasses), dtype=float)
    if len(y):
        if min(y.min(), pred.min()) < 0 or max(y.max(), pred.max()) >= nclasses:
            raise ValueError('Label outside seen-class range')
        np.add.at(cm, (y, pred), np.ones(len(y)) if weights is None else weights)
    support, predicted = cm.sum(axis=1), cm.sum(axis=0)
    tp = cm.diagonal()
    precision = np.divide(tp, predicted, out=np.zeros(nclasses), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros(nclasses), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(nclasses), where=(precision + recall) > 0)
    negative = cm.sum() - support
    fpr = np.divide(predicted - tp, negative, out=np.zeros(nclasses), where=negative > 0)
    valid = support > 0
    def mean(values):
        return float(values[valid].mean() * 100) if valid.any() else None
    metrics = {'accuracy': float(tp.sum() / cm.sum() * 100) if cm.sum() else None,
        'macro_precision': mean(precision), 'macro_recall': mean(recall), 'macro_f1': mean(f1),
        'macro_ovr_fpr': float(fpr[valid & (negative > 0)].mean() * 100) if (valid & (negative > 0)).any() else None,
        'positive_support_labels': np.flatnonzero(valid).tolist(),
        'missing_positive_support_labels': np.flatnonzero(~valid).tolist(),
        'samples': len(y), 'weighted_support': float(cm.sum())}
    rows = [{'label': i, 'support': float(support[i]),
        'precision': float(precision[i] * 100) if valid[i] else None,
        'recall': float(recall[i] * 100) if valid[i] else None,
        'f1': float(f1[i] * 100) if valid[i] else None,
        'ovr_fpr': float(fpr[i] * 100) if negative[i] > 0 else None} for i in range(nclasses)]
    return metrics, cm, rows


class RunReporter:
    def __init__(self, args):
        self.args = args
        self.run_id = str(args['run_id'])
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', self.run_id) or self.run_id in ('.', '..'):
            raise ValueError('run_id must contain ASCII letters, digits, dot, underscore or hyphen')
        self.identity = fingerprint(args)
        self.runtime_environment = runtime_versions()
        self.run_dir = Path(args['output_root']).resolve() / self.run_id
        self.already_complete = False
        self.summary_rows, self.acc_matrix = [], []
        self.run_dir.parent.mkdir(parents=True, exist_ok=True)
        container_lock_path = self.run_dir.parent / '_execution_environment.json'
        self.container_environment = json.loads(container_lock_path.read_text(encoding='utf-8')) if container_lock_path.is_file() else None
        try:
            self.run_dir.mkdir()
        except FileExistsError:
            if not args.get('resume'):
                raise FileExistsError('Run exists; use --resume to verify/retry: ' + str(self.run_dir))
            meta = json.loads((self.run_dir / 'identity.json').read_text(encoding='utf-8'))
            if meta['fingerprint'] != self.identity['fingerprint']:
                raise ValueError('Code/config/data/order changed; choose a new run_id.')
            if not (self.run_dir / '_runtime_environment.json').is_file():
                raise ValueError('Existing run lacks a runtime environment lock; use a new run_id.')
            immutable_json_lock(self.run_dir / '_runtime_environment.json', self.runtime_environment, 'Runtime environment')
            saved_container_path = self.run_dir / '_execution_environment.json'
            saved_container = json.loads(saved_container_path.read_text(encoding='utf-8')) if saved_container_path.is_file() else None
            if saved_container != self.container_environment:
                raise ValueError('Container environment changed or disappeared; use a new output_root.')
            if (self.run_dir / 'DONE.json').exists():
                valid, reason = verify_complete(self.run_dir, self.identity['fingerprint'])
                if not valid:
                    raise ValueError('Completed run integrity check failed: ' + reason)
                self.already_complete = True
                return
            status_path = self.run_dir / 'status.json'
            if status_path.exists():
                status = json.loads(status_path.read_text(encoding='utf-8'))
                if status.get('state') == 'RUNNING':
                    if status.get('host') == socket.gethostname() and psutil.pid_exists(status.get('pid', -1)):
                        raise RuntimeError('Run is still active: ' + str(self.run_dir))
                    if status.get('host') != socket.gethostname() and not args.get('retry_stale'):
                        raise RuntimeError('Run was active on another host; verify stopped before --retry-stale.')
        write_json(self.run_dir / 'identity.json', self.identity)
        immutable_json_lock(self.run_dir / '_runtime_environment.json', self.runtime_environment, 'Runtime environment')
        if self.container_environment is not None:
            immutable_json_lock(self.run_dir / '_execution_environment.json', self.container_environment, 'Container environment')
        attempts = self.run_dir / 'attempts'
        attempts.mkdir(exist_ok=True)
        index = max([int(p.name) for p in attempts.iterdir() if p.is_dir() and p.name.isdigit()] + [0]) + 1
        self.attempt_dir = attempts / '{:04d}'.format(index)
        self.attempt_dir.mkdir()
        write_json(self.attempt_dir / 'config.json', args)
        write_json(self.attempt_dir / 'runtime_environment.json', self.runtime_environment)
        if self.container_environment is not None:
            write_json(self.attempt_dir / 'execution_environment.json', self.container_environment)
        receipt = os.getenv('KINDROID_DATA_RECEIPT')
        if receipt:
            verified = json.loads(Path(receipt).read_text(encoding='utf-8'))
            if not verified.get('ok'):
                raise ValueError('Data verification receipt is not successful')
            if not any(item['manifest_sha256'] == self.identity['manifest_sha256'] for item in verified['datasets'].values()):
                raise ValueError('Verified receipt does not cover this manifest')
            write_json(self.attempt_dir / 'data_verification_receipt.json', verified)
        write_json(self.attempt_dir / 'environment.json', {'python': platform.python_version(),
            'platform': platform.platform(), 'torch': torch.__version__, 'cuda_runtime': torch.version.cuda,
            'cudnn': torch.backends.cudnn.version(), 'host': socket.gethostname(), 'pid': os.getpid(),
            'cuda_visible_devices': os.getenv('CUDA_VISIBLE_DEVICES')})
        self.started = time.time()
        self._status('RUNNING')

    def _status(self, state, **extra):
        write_json(self.run_dir / 'status.json', {'state': state, 'run_id': self.run_id,
            'host': socket.gethostname(), 'pid': os.getpid(), 'updated_unix': time.time(),
            'attempt': self.attempt_dir.relative_to(self.run_dir).as_posix(), **extra})

    def attach(self, manager, device):
        for field, actual in (('manifest', manager.manifest_path), ('class_order_file', manager.order_path)):
            expected = Path(self.args[field])
            if not expected.is_absolute():
                expected = Path(self.args['data_root']) / expected
            actual = Path(actual).resolve()
            if actual != expected.resolve():
                raise ValueError('DataManager ' + field + ' path differs from run identity: ' + str(actual))
            if sha256(actual) != self.identity[field + '_sha256']:
                raise ValueError('DataManager ' + field + ' content differs from run identity')
        self.manager, self.device = manager, device
        self.names = list(manager.class_names)
        self.increments = [manager.get_task_size(i) for i in range(manager.nb_tasks)]
        write_json(self.attempt_dir / 'class_map.json', {i: name for i, name in enumerate(self.names)})
        write_json(self.attempt_dir / 'task_protocol.json', {'increments': self.increments,
            'class_names': self.names, 'class_order': list(manager._class_order), 'expected_tasks': manager.nb_tasks,
            'macro_definition': 'mean over seen labels with positive test support',
            'fpr_definition': 'one-vs-rest malware family FPR; not benign false-alarm rate'})
        device_info = {'type': self.device.type}
        if self.device.type == 'cuda':
            device_info.update(name=torch.cuda.get_device_name(self.device),
                total_memory_bytes=torch.cuda.get_device_properties(self.device).total_memory)
        else:
            device_info['name'] = platform.processor()
        write_json(self.attempt_dir / 'device.json', device_info)

    def _metadata(self, path):
        metadata = self.manager.sample_metadata
        return metadata.get(str(Path(str(path)).resolve()), metadata.get(os.path.normcase(os.path.abspath(str(path))), {}))

    def _evaluate(self, learner, loader, directory, latency=False, network=None, model_role=None):
        directory.mkdir(parents=True, exist_ok=False)
        if network is None:
            network = learner._network
        network.eval()
        nclasses = int(learner._total_classes)
        targets, predictions, cnn_predictions, indices = [], [], [], []
        primary = getattr(learner, 'primary_classifier', 'cnn')
        means = None
        if primary == 'nme':
            means = torch.as_tensor(learner._class_means, dtype=torch.float32, device=self.device)
            if means.shape[0] != nclasses or not bool(torch.isfinite(means).all()):
                raise ValueError('NME requires finite exemplar means for every seen class; no silent CNN fallback')
        def forward_predict(inputs, check_output=False):
            outputs = network(inputs)
            logits = outputs['logits'][:, :nclasses]
            if check_output and not torch.isfinite(logits).all():
                raise FloatingPointError('Non-finite {} logits during evaluation at task {}'.format(
                    model_role or primary, learner._cur_task))
            cnn = logits.argmax(1)
            if primary == 'nme':
                vectors = outputs.get('features')
                if vectors is None:
                    vectors = network.extract_vector(inputs)
                vectors = vectors / (torch.linalg.vector_norm(vectors, dim=1, keepdim=True) + 1e-8)
                return torch.cdist(vectors, means).argmin(1), cnn
            return cnn, cnn
        first_input = None
        with preserve_rng(), ResourceMonitor(self.device) as monitor, torch.inference_mode():
            for ids, inputs, target in loader:
                inputs = inputs.to(self.device)
                if first_input is None:
                    first_input = inputs[:1].detach()
                primary_pred, cnn_pred = forward_predict(inputs, check_output=True)
                predictions.extend(primary_pred.cpu().tolist())
                cnn_predictions.extend(cnn_pred.cpu().tolist())
                targets.extend(target.tolist())
                indices.extend(ids.tolist() if hasattr(ids, 'tolist') else list(ids))
            latency_result = None
            if latency and first_input is not None:
                warmup = int(self.args.get('latency_warmup', 10))
                repeats = int(self.args.get('latency_repeats', 50))
                if repeats < 2 or warmup < 0:
                    raise ValueError('latency_repeats >=2 and latency_warmup >=0 required')
                def sync():
                    if self.device.type == 'cuda':
                        torch.cuda.synchronize(self.device)
                for _ in range(warmup):
                    forward_predict(first_input)
                sync()
                timings = []
                for _ in range(repeats):
                    sync()
                    start = time.perf_counter()
                    forward_predict(first_input)
                    sync()
                    timings.append((time.perf_counter() - start) * 1000)
                latency_result = {'batch': 1, 'warmup': warmup, 'repeats': repeats,
                    'median_ms': float(np.median(timings)), 'p95_ms': float(np.percentile(timings, 95)),
                    'samples_ms': timings, 'scope': 'model and primary classifier; excludes transforms, transfer and decoding',
                    'dtype': str(first_input.dtype)}
        y, pred = np.asarray(targets, dtype=int), np.asarray(predictions, dtype=int)
        images = loader.dataset.images
        records, groups = [], []
        for index, truth, guess, cnn_guess in zip(indices, y, pred, cnn_predictions):
            path = str(images[int(index)])
            info = self._metadata(path)
            if not info.get('sample_id') or not info.get('group_id'):
                raise ValueError('Missing sample metadata for test path: ' + path)
            groups.append(str(info['group_id']))
            records.append({'sample_id': info['sample_id'], 'path': info.get('path', path),
                'group_id': info['group_id'], 'predictor': primary, 'true_label': int(truth),
                'pred_label': int(guess), 'cnn_pred_label': int(cnn_guess),
                'true_family': self.names[int(truth)], 'pred_family': self.names[int(guess)]})
        with (directory / 'predictions.tsv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['sample_id', 'path', 'group_id', 'predictor', 'true_label',
                'pred_label', 'cnn_pred_label', 'true_family', 'pred_family'], delimiter='\t')
            writer.writeheader()
            writer.writerows(records)
        np.savez_compressed(directory / 'predictions.npz', target=y, prediction=pred, cnn_prediction=np.asarray(cnn_predictions),
            sample_id=np.asarray([r['sample_id'] for r in records]), group_id=np.asarray(groups))
        metrics, cm, rows = score_predictions(y, pred, nclasses)
        metrics['predictor'] = primary
        if model_role is not None:
            metrics['model_role'] = model_role
        metrics['cnn_auxiliary'] = score_predictions(y, cnn_predictions, nclasses)[0]
        counts = Counter(zip(y.tolist(), groups))
        weights = np.asarray([1.0 / counts[(int(label), group)] for label, group in zip(y, groups)])
        metrics['group_equal_weight'] = score_predictions(y, pred, nclasses, weights)[0]
        init, known = int(self.args['init_cls']), int(learner._known_classes)
        regions = {'base_B': (0, init), 'previous_incremental_A': (init, known),
                   'current_new_N': (known, nclasses), 'all_old': (0, known)}
        for name, (low, high) in regions.items():
            mask = (y >= low) & (y < high)
            selected = [r for r in rows if low <= r['label'] < high and r['support'] > 0]
            metrics[name] = {'accuracy': float(np.mean(y[mask] == pred[mask]) * 100) if mask.any() else None,
                'samples': int(mask.sum()), 'positive_support_labels': [r['label'] for r in selected],
                'definition': 'conditional accuracy; class P/R/F1 from full seen-class confusion matrix'}
            for metric, column in (('macro_precision', 'precision'), ('macro_recall', 'recall'), ('macro_f1', 'f1')):
                metrics[name][metric] = float(np.mean([r[column] for r in selected])) if selected else None
        for row in rows:
            row['family'] = self.names[row['label']]
            row['unique_content_groups'] = len(set(g for label, g in zip(y, groups) if label == row['label']))
        metrics['unique_content_groups'] = len(counts)
        metrics['latency'] = latency_result
        metrics['evaluation_resources'] = monitor.result()
        write_json(directory / 'metrics.json', metrics)
        write_json(directory / 'per_class.json', rows)
        np.save(directory / 'confusion_matrix.npy', cm)
        np.savetxt(directory / 'confusion_matrix.csv', cm, delimiter=',', fmt='%.8g')
        (directory / 'report.txt').write_text(json.dumps({'metrics': metrics, 'per_class': rows},
            ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        return metrics, y, pred

    def capture_intermediate(self, learner, loader, stage):
        if stage != 'preprune':
            raise ValueError('Unsupported intermediate stage: ' + stage)
        target = self.attempt_dir / 'task_{:03d}'.format(learner._cur_task) / stage
        self._evaluate(learner, loader, target)

    def _save_network(self, network, checkpoint, learner, task, role, class_means):
        if isinstance(network, torch.nn.DataParallel):
            network = network.module
        state = {key: value.detach().cpu() for key, value in network.state_dict().items()}
        torch.save({'state_dict': state, 'task': task, 'seen_classes': learner._total_classes,
            'class_names': self.names[:learner._total_classes], 'fingerprint': self.identity['fingerprint'],
            'predictor': getattr(learner, 'primary_classifier', 'cnn'), 'model_role': role,
            'class_means': torch.as_tensor(class_means) if class_means is not None else None}, checkpoint)
        params = list(network.parameters())
        stats = {'total_parameters': sum(p.numel() for p in params),
            'trainable_parameters': sum(p.numel() for p in params if p.requires_grad),
            'nonzero_parameters': sum(int(torch.count_nonzero(p).item()) for p in params),
            'checkpoint_file': checkpoint.name, 'checkpoint_bytes': checkpoint.stat().st_size,
            'checkpoint_scope': 'full state_dict including training heads with class means when available',
            'model_role': role,
            'branches': len(network.convnets) if hasattr(network, 'convnets') else 1}
        return stats

    def capture_final(self, learner, task, resource):
        directory = self.attempt_dir / 'task_{:03d}'.format(task)
        directory.mkdir(exist_ok=True)
        author = getattr(learner, 'author_protocol', False)
        role = ('initial' if task == 0 else 'expanded_teacher') if author else 'student'
        metrics, y, pred = self._evaluate(learner, learner.test_loader, directory / 'final', latency=True,
                                           model_role=role)
        model_stats = self._save_network(learner._network, directory / (role + '.pt'), learner, task,
                                         role, getattr(learner, '_class_means', None))
        model_stats.update(primary_checkpoint_bytes=model_stats['checkpoint_bytes'],
                           primary_checkpoint_file=model_stats['checkpoint_file'])
        if not author:
            model_stats['student_training_checkpoint_bytes'] = model_stats['checkpoint_bytes']
        auxiliary = None
        if author:
            if model_stats['branches'] != (1 if task == 0 else 2):
                raise RuntimeError('Unexpected branch count of primary FOSTER network')
            support = {'actual_training_counts': learner.cls_num_list,
                       'loss_support_counts': getattr(learner, 'loss_support', None)}
            if task:
                support.update(nominal_old_class_quota=learner.samples_old_class,
                               boosting_weights=learner.boosting_weights,
                               compression_weights=learner.per_cls_weights.cpu().tolist())
                student = learner._snet
                if student is learner._network or len(student.convnets) != 1:
                    raise RuntimeError('Expected a separate single-backbone compressed student')
                student_metrics, _, _ = self._evaluate(learner, learner.test_loader, directory / 'compressed_student',
                                                        network=student, model_role='compressed_student', latency=True)
                auxiliary = {'accuracy': student_metrics['accuracy'], 'macro_f1': student_metrics['macro_f1'],
                             'evaluation_resources': student_metrics['evaluation_resources'],
                             'model': self._save_network(student, directory / 'compressed_student.pt', learner,
                                                         task, 'compressed_student', None)}
            write_json(directory / 'foster_support.json', support)
        memory_records = []
        for image, target in zip(learner._data_memory, learner._targets_memory):
            info = self._metadata(image)
            if not info.get('sample_id') or not info.get('group_id'):
                raise ValueError('Missing exemplar metadata: ' + str(image))
            memory_records.append({'sample_id': info['sample_id'], 'path': info.get('path', str(image)),
                'group_id': info['group_id'], 'label': int(target)})
        unique_paths = set(str(p) for p in learner._data_memory)
        replay_bytes = sum(Path(p).stat().st_size for p in unique_paths)
        write_json(directory / 'exemplars.json', {'entries': memory_records, 'slots': len(memory_records),
            'selection_model_role': role,
            'unique_samples': len(set(r['sample_id'] for r in memory_records)),
            'unique_groups': len(set(r['group_id'] for r in memory_records)),
            'unique_image_file_bytes': replay_bytes,
            'construction_log': getattr(learner, '_exemplar_log', [])})
        write_json(directory / 'resources.json', {'training_and_memory': resource, 'model': model_stats,
            'calibration_slots': int(getattr(learner, 'calibration_size', 0)),
            'phase_profiles': [p for p in getattr(learner, '_phase_profiles', []) if p.get('task') == task],
            'pruning': [p for p in getattr(learner, '_prune_records', []) if p.get('task') == task]})
        epochs = [r for r in getattr(learner, '_epoch_records', []) if r.get('task') == task]
        if not epochs and (directory / 'epochs.jsonl').is_file():
            epochs = [json.loads(line) for line in (directory / 'epochs.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
        write_json(directory / 'epochs.json', epochs)
        (directory / 'epochs.txt').write_text('\n'.join(json.dumps(row, ensure_ascii=False, default=str) for row in epochs), encoding='utf-8')
        row, start = [], 0
        for i, count in enumerate(self.increments):
            mask = (y >= start) & (y < start + count)
            row.append(float(np.mean(y[mask] == pred[mask]) * 100) if i <= task and mask.any() else None)
            start += count
        self.acc_matrix.append(row)
        valid = [j for j in range(task) if row[j] is not None and self.acc_matrix[j][j] is not None]
        bwt = float(np.mean([row[j] - self.acc_matrix[j][j] for j in valid])) if valid else None
        forgetting = float(np.mean([max(self.acc_matrix[i][j] for i in range(j, task + 1)
            if self.acc_matrix[i][j] is not None) - row[j] for j in valid])) if valid else None
        task_summary = {'task': task, 'accuracy': metrics['accuracy'], 'macro_f1': metrics['macro_f1'],
            'average_forgetting': forgetting, 'backward_transfer': bwt,
            'task_accuracy_row': row, 'model': model_stats, 'resources': resource,
            'evaluation_resources': metrics['evaluation_resources']}
        task_summary['primary_model_role'] = role
        if auxiliary is not None:
            task_summary['compressed_student'] = auxiliary
        self.summary_rows.append(task_summary)
        write_json(directory / 'stage_summary.json', task_summary)
        (directory / 'stage_report.txt').write_text(json.dumps(task_summary, indent=2, ensure_ascii=False), encoding='utf-8')
        write_json(self.attempt_dir / 'accuracy_matrix.json', self.acc_matrix)
        self._status('RUNNING', completed_tasks=len(self.summary_rows), expected_tasks=len(self.increments))

    def save_after_task(self, task, resource):
        directory = self.attempt_dir / 'task_{:03d}'.format(task)
        write_json(directory / 'after_task_resources.json', resource)
        row = self.summary_rows[task]
        row['after_task_resources'] = resource
        phases = [row['resources'], row['evaluation_resources'], resource]
        row['whole_stage'] = {
            key: max(phase.get(key, 0) for phase in phases) for key in (
                'cuda_peak_allocated_bytes', 'cuda_peak_reserved_bytes', 'process_tree_rss_sampled_peak_bytes')}
        row['whole_stage']['measured_phase_wall_seconds'] = sum(phase.get('wall_seconds', 0) for phase in phases)
        row['whole_stage']['wall_scope'] = 'training/memory, final evaluation and teacher-copy phases; excludes artifact serialization'
        if 'compressed_student' in row:
            row['whole_stage']['wall_scope'] = 'training/memory, primary expanded-model evaluation and after_task; auxiliary student evaluation and serialization excluded'
        write_json(directory / 'stage_summary.json', row)
        (directory / 'stage_report.txt').write_text(json.dumps(row, indent=2, ensure_ascii=False), encoding='utf-8')

    def complete(self):
        if len(self.summary_rows) != len(self.increments):
            raise RuntimeError('Incomplete stage count')
        valid = [row['accuracy'] for row in self.summary_rows if row['accuracy'] is not None]
        summary = {'run_id': self.run_id, 'identity': self.identity, 'completed_tasks': len(self.summary_rows),
            'average_accuracy': float(np.mean(valid)) if valid else None,
            'final_accuracy': self.summary_rows[-1]['accuracy'], 'final_macro_f1': self.summary_rows[-1]['macro_f1'],
            'final_forgetting': self.summary_rows[-1]['average_forgetting'],
            'final_bwt': self.summary_rows[-1]['backward_transfer'], 'stages': self.summary_rows,
            'total_wall_seconds': time.time() - self.started,
            'evaluation': 'sample-weighted accuracy; macro over positive-support seen classes; group metrics in stage files',
            'forgetting_definition': 'mean_j(max_{i=j..t} A[i,j] - A[t,j]); exclude current and unsupported tasks',
            'bwt_definition': 'mean_j(A[t,j] - A[j,j]); exclude current and unsupported tasks',
            'checkpoint_note': 'student inference checkpoints; interrupted runs restart in a new attempt'}
        author = self.args.get('foster_protocol') == 'author_default_evaluation_and_rehearsal'
        if author:
            summary['foster_protocol'] = self.args['foster_protocol']
            summary['checkpoint_note'] = 'T0 initial; subsequent primary expanded teacher and auxiliary compressed student in separate checkpoints. Next stage expands the compressed student.'
        write_json(self.attempt_dir / 'summary.json', summary)
        (self.attempt_dir / 'report.txt').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        required = ['config.json', 'environment.json', 'device.json', 'class_map.json', 'task_protocol.json',
                    'summary.json', 'report.txt', 'accuracy_matrix.json', 'runtime_environment.json']
        if self.container_environment is not None:
            required.append('execution_environment.json')
        if (self.attempt_dir / 'data_verification_receipt.json').is_file():
            required.append('data_verification_receipt.json')
        for task in range(len(self.increments)):
            prefix = 'task_{:03d}/'.format(task)
            required += [prefix + name for name in ('exemplars.json', 'resources.json', 'epochs.json',
                'epochs.txt', 'stage_summary.json', 'stage_report.txt', 'after_task_resources.json',
                'final/predictions.tsv', 'final/predictions.npz', 'final/metrics.json', 'final/per_class.json',
                'final/confusion_matrix.npy', 'final/confusion_matrix.csv', 'final/report.txt')]
            required.append(prefix + self.summary_rows[task]['model']['primary_checkpoint_file'])
            if author:
                required.append(prefix + 'foster_support.json')
                if task:
                    required.append(prefix + 'compressed_student.pt')
                    required += [prefix + 'compressed_student/' + name for name in ('predictions.tsv', 'predictions.npz',
                        'metrics.json', 'per_class.json', 'confusion_matrix.npy', 'confusion_matrix.csv', 'report.txt')]
            if self.args['model_name'] == 'mtkdcilf' and task > 0:
                required += [prefix + 'preprune/' + name for name in ('predictions.tsv', 'predictions.npz',
                    'metrics.json', 'per_class.json', 'confusion_matrix.npy', 'confusion_matrix.csv', 'report.txt')]
        artifacts = {'_runtime_environment.json': {'bytes': (self.run_dir / '_runtime_environment.json').stat().st_size,
                                                  'sha256': sha256(self.run_dir / '_runtime_environment.json')}}
        if self.container_environment is not None:
            artifacts['_execution_environment.json'] = {'bytes': (self.run_dir / '_execution_environment.json').stat().st_size,
                                                        'sha256': sha256(self.run_dir / '_execution_environment.json')}
        for name in required:
            path = self.attempt_dir / name
            if not path.is_file():
                raise RuntimeError('Required artifact missing: ' + name)
            artifacts[path.relative_to(self.run_dir).as_posix()] = {'bytes': path.stat().st_size, 'sha256': sha256(path)}
        write_json(self.run_dir / 'DONE.json', {'fingerprint': self.identity['fingerprint'],
            'expected_tasks': len(self.increments), 'completed_tasks': len(self.summary_rows),
            'attempt': self.attempt_dir.relative_to(self.run_dir).as_posix(), 'artifacts': artifacts})
        self._status('COMPLETE', completed_tasks=len(self.increments), expected_tasks=len(self.increments))

    def fail(self, error):
        (self.attempt_dir / 'failure.txt').write_text(error, encoding='utf-8')
        self._status('FAILED', completed_tasks=len(self.summary_rows), error=error[-4000:])
