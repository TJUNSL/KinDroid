"""Standard-library run identity helpers; safe on SLURM login nodes."""
import hashlib
import json
import os
from pathlib import Path


def immutable_json_lock(path, value, description):
    """Create once; reject identity changes instead of overwriting old evidence."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open('x', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError:
        existing = json.loads(path.read_text(encoding='utf-8'))
        if existing != value:
            raise ValueError(description + ' changed; use a new run_id/output_root. Existing lock: ' + str(path))
    return value


def lock_container_environment(output_root, sif):
    sif = Path(sif).resolve()
    value = {'kind': 'singularity_sif', 'sif_sha256': sha256(sif), 'sif_bytes': sif.stat().st_size}
    immutable_json_lock(Path(output_root) / '_execution_environment.json', value, 'Container environment')
    return value

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding='utf-8')
    os.replace(temp, path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(args):
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    # Ignore virtual environments, large image trees and previous outputs.
    sources = list(root.glob('*.py'))
    for folder in ('models', 'convs', 'utils'):
        sources.extend((root / folder).rglob('*.py'))
    for path in sorted(sources):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    excluded = {'device', 'data_root', 'output_root', 'config', 'resume', 'retry_stale', 'run_id',
                'run_dir', 'logfilename', 'stage_callback'}
    config = {key: value for key, value in args.items() if key not in excluded}
    result = {'code_sha256': digest.hexdigest(),
              'config_sha256': hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()}
    for field in ('manifest', 'class_order_file'):
        path = Path(args[field])
        if not path.is_absolute():
            path = Path(args['data_root']) / path
        result[field + '_sha256'] = sha256(path)
    result['fingerprint'] = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
    return result


def verify_complete(run_dir, expected_fingerprint=None):
    run_dir = Path(run_dir)
    try:
        receipt = json.loads((run_dir / 'DONE.json').read_text(encoding='utf-8'))
        if expected_fingerprint and receipt['fingerprint'] != expected_fingerprint:
            return False, 'fingerprint mismatch'
        if receipt['completed_tasks'] != receipt['expected_tasks'] or receipt['expected_tasks'] <= 0:
            return False, 'incomplete task count'
        if not receipt['artifacts']:
            return False, 'empty artifact manifest'
        for relpath, meta in receipt['artifacts'].items():
            path = (run_dir / relpath).resolve()
            path.relative_to(run_dir.resolve())
            if not path.is_file() or path.stat().st_size != meta['bytes'] or sha256(path) != meta['sha256']:
                return False, 'artifact mismatch: ' + relpath
        return True, 'complete'
    except (OSError, KeyError, ValueError, TypeError) as error:
        return False, str(error)
