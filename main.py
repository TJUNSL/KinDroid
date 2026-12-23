"""KinDroid entry point: python main.py --config=./exps/kindroid.json"""
import argparse
import copy
import json
from pathlib import Path

from utils.controls import AUGMENTATION, OPTIONS, PAIRING, apply_control
from utils.inputs import INDEX, ROOT, dataset_key, prepare


def setup_parser():
    parser = argparse.ArgumentParser(description="Class-incremental Android malware family classification")
    parser.add_argument("--config", default=str(ROOT / "exps" / "kindroid.json"),
                        help="JSON file in exps/ (default: kindroid.json)")
    parser.add_argument("--dataset", help="amd, vs or years (defaults to the JSON setting)")
    parser.add_argument("--seed", type=int, nargs="+", help="One or more training seeds, e.g. 1993 1994 1995")
    parser.add_argument("--data-root", help="Image directory or a published ZIP path, including either VirusShareImg part")
    parser.add_argument("--output-root", help="Results and input cache directory (default: ./runs)")
    parser.add_argument("--device", help="Visible GPU index, or cpu for a local test")
    parser.add_argument("--control", choices=OPTIONS, help="Optional control from the paper or supplement")
    parser.add_argument("--smoke", action="store_true", help="Test four short stages on 36 AMD images")
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--dry-run", action="store_true", help="Print settings without reading images or training")
    checks.add_argument("--verify-only", action="store_true", help="Verify one dataset without training or writing a cache")
    checks.add_argument("--verify-all", action="store_true", help="Verify AMD, VirusShareImg and VirusShareYearsImg together")
    return parser


def load_json(settings_path):
    with open(settings_path, encoding="utf-8-sig") as source:
        return json.load(source)


def plan(options):
    base = load_json(options.config)
    model = base["model_name"].lower()
    method = "kindroid" if model in ("kindroid", "mtkdcilf") else model
    if method not in ("kindroid", "replay", "icarl", "bic", "foster"):
        raise ValueError(f"Unknown model: {model}")
    if options.smoke and (options.dataset or options.seed):
        raise ValueError("--smoke uses the separate AMD test split and seed 1993. Omit --dataset and --seed.")
    if options.smoke and options.control and options.control not in PAIRING + AUGMENTATION:
        raise ValueError("The short test covers the five methods and the paired fine-tuning controls.")
    key = "smoke" if options.smoke else dataset_key(options.dataset or base["dataset"])
    spec = INDEX[key]
    for field in ("dataset", "temporal_claim", "manifest", "class_order_file"):
        base[field] = spec[field]
    # Changing the dataset on the command line also selects the corresponding
    # family schedule and replay budget. A custom JSON can still change these.
    for field in ("init_cls", "increment", "memory_size"):
        if options.dataset or options.smoke or field not in base:
            base[field] = spec[field]
    if options.device:
        base["device"] = [options.device]
    if options.data_root:
        base["data_root"] = options.data_root
    if options.output_root:
        base["output_root"] = options.output_root
    base["engine_profile"] = {"kindroid": "paired", "foster": "matched"}.get(method, "baseline")
    if options.smoke:
        base.update(batch_size=4, num_workers=0, torch_num_threads=4, latency_repeats=3,
                    latency_warmup=1, purpose="real_image_integration_smoke_not_paper_results")
        if options.control in AUGMENTATION:
            # The replay view cache reproduces a worker's random flip sequence.
            base["num_workers"] = 1
        for stage in ("init_epochs", "epochs", "bias_epochs", "boosting_epochs",
                      "compression_epochs", "prune_epochs"):
            base[stage] = 1
    seeds = [1993] if options.smoke else (options.seed or base.get("seed", [1993]))
    if isinstance(seeds, int):
        seeds = [seeds]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Select one or more distinct seeds.")
    runs = []
    for seed in seeds:
        if not isinstance(seed, int) or not 0 <= seed < 2**32:
            raise ValueError("Training seeds must be unsigned 32-bit integers.")
        cfg = copy.deepcopy(base)
        label = apply_control(cfg, key, method, options.control, seed)
        run_id = f"smoke_{label}" if options.smoke else f"{key}_{label}_s{seed}"
        cfg.update(seed=[seed], prefix=run_id, run_id=run_id)
        runs.append(cfg)
    return key, runs


def main(argv=None):
    parser = setup_parser()
    options = parser.parse_args(argv)
    try:
        key, runs = plan(options)
        if options.dry_run:
            print(json.dumps(runs, indent=2))
            return
        output = Path(runs[0]["output_root"]).expanduser().resolve()
        source = Path(runs[0]["data_root"])
        if options.verify_all:
            if options.smoke or options.dataset or options.control:
                raise ValueError("Use --verify-all without --dataset, --smoke or --control.")
            for dataset in ("amd", "vs", "years"):
                prepare(dataset, source, output, verify_only=True)
            return
        verified = prepare(key, source, output, verify_only=options.verify_only)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    if options.verify_only:
        return
    from trainer import train
    for cfg in runs:
        cfg.update(verified, output_root=str(output), config=str(Path(options.config).resolve()),
                   resume=True, retry_stale=False)
        train(cfg)


if __name__ == "__main__":
    main()
