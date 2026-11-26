"""
Cross-check an IR built from a .tflite file against a MAESTRO-style model spec (.m) of the same model, such as BMsemi's
Yolo26n_full_model_spec.m. Each layer of the spec names the TFLite op it was parsed from ("Parsed from CONV_2D op 2"),
so layers are matched by op index, not by name or order.

Spec dimensions: K, C, R, S and the INPUT size Y, X (MAESTRO convention); a DepthwiseConv layer may write C as 1
(one input channel per output channel) or as K: both are accepted.
"""
import re

_LAYER = re.compile(r"Layer\s+(\w+)\s*\{(.*?)\n    \}", re.S)
_TYPE = re.compile(r"Type:\s*(\w+)")
_STRIDE = re.compile(r"Stride\s*\{\s*X:\s*(\d+)\s*,\s*Y:\s*(\d+)\s*\}")
_DIMS = re.compile(r"Dimensions\s*\{([^}]*)\}")
_FROM = re.compile(r"Parsed from\s+(\w+)\s+op\s+(\d+)")


def parse(text):
    """-> [{name, type, stride, dims{K,C,R,S,Y,X}, tflite_op, tflite_index}] in file order."""
    out = []
    for name, body in _LAYER.findall(text):
        d = _DIMS.search(body)
        f = _FROM.search(body)
        st = _STRIDE.search(body)
        dims = {k: int(v) for k, v in re.findall(r"(\w+)\s*:\s*(\d+)", d.group(1))} if d else {}
        out.append({"name": name, "type": (_TYPE.search(body) or [None, None])[1], "dims": dims,
                    "stride": (int(st.group(2)), int(st.group(1))) if st else None,
                    "tflite_op": f.group(1) if f else None, "tflite_index": int(f.group(2)) if f else None})
    return out


def crosscheck(ir, text):
    """{"spec_layers", "matched", "mismatches": [...], "unmatched_spec": [...], "ir_not_in_spec": [...]}"""
    from x2c.compiler.ir import MATRIX_OPS
    spec = parse(text)
    by_index = {n.origin.get("tflite_index"): n for n in ir.nodes if n.op in MATRIX_OPS}
    by_name = ir.by_name()
    mism, unmatched, seen = [], [], set()
    for L in spec:
        n = by_index.get(L["tflite_index"])
        if n is None:
            unmatched.append(L["name"])
            continue
        seen.add(n.name)
        a, d = n.attrs, L["dims"]
        src = by_name[n.inputs[0]].out.shape
        want = {"K": a["K"], "R": a["R"], "S": a["S"], "Y": src[2], "X": src[3]}
        bad = [f"{k} spec {d.get(k)} vs model {v}" for k, v in want.items() if d.get(k) != v]
        c_ok = d.get("C") == a["C"] or (n.op == "depthwise_conv2d" and d.get("C") in (1, a["C"]))
        if not c_ok:
            bad.append(f"C spec {d.get('C')} vs model {a['C']}")
        if L["stride"] and L["stride"] != (a["stride"], a["stride"]):
            bad.append(f"stride spec {L['stride']} vs model {a['stride']}")
        if bad:
            mism.append({"spec_layer": L["name"], "ir_node": n.name, "differences": bad})
    return {"spec_layers": len(spec), "matched": len(spec) - len(unmatched) - len(mism), "mismatches": mism,
            "unmatched_spec": unmatched, "ir_not_in_spec": sorted(set(by_index[k].name for k in by_index) - seen)}
