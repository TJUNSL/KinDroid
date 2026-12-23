"""Reproduce the main and supplementary comparisons from the five JSON files."""

MEMORY = ("memory_1000", "memory_2000", "memory_3000", "memory_5000", "memory_6000")
LONG = ("long_p01", "long_per_image")
VS_ONLY = MEMORY + LONG + ("prune_p00", "prune_p10")
AMD_ONLY = ("eset_none", "eset_uniform", "pad")
PAIRING = ("prev_targets", "fixed_weight", "prev_ranking", "random_pairs")
AUGMENTATION = ("aug_balanced", "aug_noise", "aug_both")
OPTIONS = ("per_image", "prune_p01") + PAIRING + AUGMENTATION + AMD_ONLY + VS_ONLY


def apply_control(config, key, method, option, seed):
    """Modify one independent settings dictionary and return its experiment name."""
    if not option:
        return method
    if option not in OPTIONS:
        raise ValueError(f"Unknown control: {option}")
    if option in AMD_ONLY and key != "amd":
        raise ValueError(f"Use --dataset amd with --control {option}")
    if option in VS_ONLY and key != "vs":
        raise ValueError(f"Use --dataset vs with --control {option}")
    if option == "pad":
        if method == "kindroid":
            raise ValueError("Use --control pad with Replay, iCaRL, BiC or FOSTER.")
        config["oversample"] = "source_last"
        return method + "_eset"
    if method != "kindroid":
        raise ValueError(f"Use exps/kindroid.json with --control {option}")

    if option in PAIRING:
        config["ablation_arm"] = option
        if option == "prev_targets":
            config["teacher_mode"] = "prev_segmented"
        elif option == "fixed_weight":
            config["lambda_mode"] = "fixed"
        elif option == "prev_ranking":
            config["gap_strategy"] = "previous_matched"
        elif option == "random_pairs":
            config["gap_selection"] = "random"
        return option

    if option in AUGMENTATION:
        config.update(engine_profile="augmentation", ablation_arm=option,
                      noise_gray=0 if option == "aug_balanced" else 2)
        if option != "aug_noise":
            config["oversample"] = "group_balanced"
        return option

    # These comparisons used per-image fine-tuning. Keep this reference separate
    # from paired fine-tuning so that each comparison changes the intended factor.
    config["engine_profile"] = "per_image"
    for field in list(config):
        if field.startswith("gap_") or field in ("ablation_arm", "finetune_new_weight"):
            del config[field]
    if option == "eset_none":
        config["oversample"] = "none"
    if option == "eset_uniform":
        config["oversample"] = "uniform"
    if option in MEMORY:
        config["memory_size"] = int(option.split("_")[1])
    if option in ("prune_p00", "prune_p01", "long_p01"):
        config["prune"] = False
    if option in ("prune_p00", "prune_p10"):
        config["prune_retrain"] = False
    if option in LONG:
        if seed != 1993:
            raise ValueError("The long resource comparison uses --seed 1993.")
        config.update(increment=3, purpose="resource_scaling_single_seed_not_accuracy_significance")
    return option
