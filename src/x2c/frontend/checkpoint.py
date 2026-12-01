"""Read a PyTorch checkpoint (.pt state_dict) as NumPy arrays WITHOUT PyTorch and without running its code.

    tensors = read_state_dict("tiny_mobilenetv2_digits_best.pt")     # {"features.0.0.weight": ndarray, ...}

A .pt file is a zip holding a pickle (the dict) and raw tensor bytes. A normal pickle can run any code when loaded,
so this reader allows ONLY the five names a plain state_dict uses (OrderedDict, _rebuild_tensor_v2 and the storage
types below) and refuses everything else, like torch.load(weights_only=True). Used for the team's trained
MobileNetV2 (frontend/bmsemi_models.mobilenet).
"""
import pickle
import zipfile
from collections import OrderedDict

import numpy as np

_DTYPES = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
           "LongStorage": np.int64, "IntStorage": np.int32, "ShortStorage": np.int16,
           "CharStorage": np.int8, "ByteStorage": np.uint8, "BoolStorage": np.bool_}


class _Storage:
    def __init__(self, kind):
        self.kind = kind


def _rebuild_tensor_v2(storage, offset, size, stride, *_rest):
    """A tensor = a view of its storage: shape `size`, element strides `stride`, starting at element `offset`."""
    data = storage
    item = data.itemsize
    if not size:
        return np.array(data[offset])
    view = np.lib.stride_tricks.as_strided(data[offset:], shape=tuple(size), strides=tuple(s * item for s in stride))
    return np.array(view)                                  # a copy: no view of the file's bytes survives


class _SafeUnpickler(pickle.Unpickler):
    def __init__(self, f, zf, prefix, byteorder):
        super().__init__(f)
        self.zf, self.prefix, self.order = zf, prefix, byteorder

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return _rebuild_tensor_v2
        if module == "torch" and name in _DTYPES:
            return _Storage(name)
        raise pickle.UnpicklingError(f"refused: {module}.{name} (only plain tensor state_dicts are read)")

    def persistent_load(self, pid):
        # ("storage", storage_type, key, location, numel)
        if not (isinstance(pid, tuple) and pid and pid[0] == "storage"):
            raise pickle.UnpicklingError(f"refused persistent id {pid!r}")
        kind, key = pid[1], str(pid[2])
        if not isinstance(kind, _Storage):
            raise pickle.UnpicklingError(f"refused storage type {kind!r}")
        dt = np.dtype(_DTYPES[kind.kind]).newbyteorder("<" if self.order == "little" else ">")
        return np.frombuffer(self.zf.read(f"{self.prefix}/data/{key}"), dtype=dt)


def read_state_dict(path):
    """{name: ndarray} from a .pt state_dict saved by torch.save (zip format). Raises on anything that is not plain
    tensors (a whole pickled model, custom classes, code)."""
    with zipfile.ZipFile(path) as zf:
        pkl = next((n for n in zf.namelist() if n.endswith("/data.pkl") or n == "data.pkl"), None)
        if pkl is None:
            raise ValueError(f"{path}: not a torch.save zip checkpoint (no data.pkl)")
        prefix = pkl.rsplit("/", 1)[0] if "/" in pkl else ""
        bo = f"{prefix}/byteorder" if prefix else "byteorder"
        order = zf.read(bo).decode().strip() if bo in zf.namelist() else "little"
        with zf.open(pkl) as f:
            obj = _SafeUnpickler(f, zf, prefix, order).load()
    if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
        obj = obj["state_dict"]
    if not isinstance(obj, dict) or not all(isinstance(v, np.ndarray) for v in obj.values()):
        raise ValueError(f"{path}: expected a state_dict of tensors")
    return dict(obj)
