"""Isolated, version-bound runs with final-model evaluation."""
import copy
import logging
import random
import sys
import traceback
import numpy as np
import torch
from utils.data_manager import DataManager

def train(args):
    seeds = args.get('seed', [1993])
    if isinstance(seeds, int):
        seeds = [seeds]
    for seed in seeds:
        settings = copy.deepcopy(args)
        settings['seed'] = int(seed)
        if len(seeds) > 1:
            settings['run_id'] = '{}_s{}'.format(args.get('run_id', args.get('prefix', 'run')), seed)
        _train(settings)

def _set_device(args):
    devices = args.get('device', ['0'])
    if not isinstance(devices, list):
        devices = [devices]
    if len(devices) != 1:
        raise ValueError('Select one visible device per process.')
    value = str(devices[0])
    if value in ('cpu', '-1'):
        device = torch.device('cpu')
    else:
        device = torch.device(value if value.startswith('cuda:') else 'cuda:' + value)
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable; --device cpu is for CPU validation.')
        torch.cuda.set_device(device)
    args['device'] = [device]

def _set_random(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def _train(args):
    if args['model_name'] == 'foster':
        from utils.foster_reporting import RunReporter, ResourceMonitor
    else:
        from utils.run_reporting import RunReporter, ResourceMonitor
    reporter = RunReporter(args)
    if reporter.already_complete:
        print('Verified completed run:', reporter.run_id)
        return
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
        handler.close()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', handlers=[
        logging.FileHandler(reporter.attempt_dir / 'training.log', mode='w', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)])
    try:
        _set_random(args['seed'])
        _set_device(args)
        torch.set_num_threads(int(args.get('torch_num_threads', 4)))
        args['run_dir'] = str(reporter.attempt_dir)
        args['logfilename'] = str(reporter.attempt_dir)
        args['stage_callback'] = reporter.capture_intermediate
        manager = DataManager(args['dataset'], args.get('shuffle', False), args['seed'],
                              args['init_cls'], args['increment'],
                              order_mode=args.get('class_order_mode'), args=args)
        reporter.attach(manager, args['device'][0])
        from utils import factory
        learner = factory.get_model(args['model_name'], args)
        for task in range(manager.nb_tasks):
            logging.info('TASK_START task=%d/%d run_id=%s', task, manager.nb_tasks - 1, reporter.run_id)
            with ResourceMonitor(args['device'][0]) as resource:
                learner.incremental_train(manager)
            stage_resource = resource.result()
            profiles = [p for p in getattr(learner, '_phase_profiles', []) if p.get('task') == task]
            for key in ('cuda_peak_allocated_bytes', 'cuda_peak_reserved_bytes'):
                phase_key = key.replace('cuda_', 'gpu_')
                stage_resource[key] = max([stage_resource.get(key, 0)] + [int(p.get(phase_key, p.get(key, 0))) for p in profiles])
            reporter.capture_final(learner, task, stage_resource)
            with ResourceMonitor(args['device'][0]) as teacher_copy_resource:
                learner.after_task()
            reporter.save_after_task(task, teacher_copy_resource.result())
            logging.info('TASK_COMPLETE task=%d', task)
        reporter.complete()
        logging.info('RUN_DONE run_id=%s tasks=%d', reporter.run_id, manager.nb_tasks)
    except BaseException:
        reporter.fail(traceback.format_exc())
        logging.exception('RUN_FAILED run_id=%s', reporter.run_id)
        raise
