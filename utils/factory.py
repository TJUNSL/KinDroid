"""Build the selected learner without importing unrelated training modules."""


def get_model(model_name, args):
    name = model_name.lower()
    if name in ("kindroid", "mtkdcilf"):
        if args.get("engine_profile") == "per_image":
            from models.per_image import MTKDCILF
        else:
            from models.kindroid import MTKDCILF
        return MTKDCILF(args)
    if name == "replay":
        from models.replay import Replay
        return Replay(args)
    if name == "icarl":
        from models.icarl import iCaRL
        return iCaRL(args)
    if name == "bic":
        from models.bic import BiC
        return BiC(args)
    if name == "foster":
        from models.foster import FOSTER
        return FOSTER(args)
    raise ValueError(f"Unknown model: {model_name}")
