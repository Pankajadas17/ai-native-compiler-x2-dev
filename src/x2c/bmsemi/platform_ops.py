"""
Bridge to the other platform operations (the canvas modules), called directly from Python.
Uses the same functions the GUI calls, but WITHOUT the web layer (and without GUI access).
BMsemi_Model is imported on first use, so the commands that load this file still start (and show --help) without it;
there is no fallback: using a function without BMsemi_Model raises a clear error.
"""


def _bm(module, name):
    try:
        return getattr(__import__(f"BMsemi_Model.bm_models.{module}", fromlist=[name]), name)
    except ModuleNotFoundError as e:  # no silent fallback on purpose
        raise ModuleNotFoundError("Cannot import BMsemi_Model (needed for this step). Run this from the project folder "
                                  "and make sure the BMsemi_Model folder is inside it (see README).") from e


def map_layer(p):
    """Same parameter names as the canvas 'core.map_layer' panel."""
    PEGeometry, LayerDims = _bm("core.mapping", "PEGeometry"), _bm("core.mapping", "LayerDims")
    pe = PEGeometry(rows=int(p.get("pe_rows", 64)), cols=int(p.get("pe_cols", 32)))
    dims = LayerDims(**{k: int(p[k]) for k in ("K", "C", "R", "S", "Y", "X") if k in p})
    return _bm("core.mapping", "map_layer")(dims, pe).to_dict()


def schedule_layer(*args, **kwargs):
    return _bm("models.blocks", "schedule_layer")(*args, **kwargs)


def energy_estimate(*args, **kwargs):
    return _bm("models.blocks", "energy_estimate")(*args, **kwargs)
