"""Real files in and out of a deployed model: images in, pictures / JSON out (Pillow: uv run --with pillow ...).

Inputs
  load_image(path)        PNG / JPG / BMP (Pillow), or BMsemi's bus_R_channel_640x640.txt (+ _G_, _B_) -> RGB uint8
  letterbox(img, size)    the Ultralytics preprocessing: keep the aspect ratio, pad with grey 114 to size x size
  yolo_input(img)         letterboxed RGB -> the INT8 input of a fully INT8 YOLO (scale 1/255, zero point -128)
  mnist_input(img)        any image -> 28 x 28, binary (the BMsemi edge filter's input)
Outputs
  yolo_fine_detections(...)  the same list from the tensors before an export's coarse last rounding (yolo_box_tensors)
  yolo_detections(...)    the (1, N, 6) INT8 output (x1, y1, x2, y2 in 0..1 of the 640 frame, score, class) ->
                          boxes in the ORIGINAL image's pixels, COCO names
  boxes(...)              one of the two lists above, from a run's own tensors
  draw_detections(...)    the boxes and labels drawn on the original image -> result.png
  save_gray(...)          a 2-D map (an edge map) -> PNG, scaled to 0..255
"""
import json
from pathlib import Path

import numpy as np

COCO = ("person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant stop_sign parking_meter "
        "bench bird cat dog horse sheep cow elephant bear zebra giraffe backpack umbrella handbag tie suitcase frisbee "
        "skis snowboard sports_ball kite baseball_bat baseball_glove skateboard surfboard tennis_racket bottle "
        "wine_glass cup fork knife spoon bowl banana apple sandwich orange broccoli carrot hot_dog pizza donut cake "
        "chair couch potted_plant bed dining_table toilet tv laptop mouse remote keyboard cell_phone microwave oven "
        "toaster sink refrigerator book clock vase scissors teddy_bear hair_drier toothbrush").split()


def _pil():
    try:
        from PIL import Image, ImageDraw
        return Image, ImageDraw
    except ImportError as e:
        raise RuntimeError("images need Pillow: run the command as  uv run --with pillow x2c ...") from e


def load_image(path):
    """An RGB uint8 array (H, W, 3). BMsemi's channel text files: give any of bus_R/G/B_channel_640x640.txt."""
    import re
    path = Path(path)
    if path.suffix == ".txt" and re.search(r"_[RGB]_channel", path.name):
        from x2c.verification.tflite import read_image
        files = [path.with_name(re.sub(r"_[RGB]_channel", f"_{c}_channel", path.name)) for c in "RGB"]
        return np.asarray(read_image(*files), dtype=np.uint8)
    Image, _ = _pil()
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def letterbox(img, size=640, fill=114):
    """(size, size, 3) uint8 + how to map back: (scale, pad_x, pad_y)."""
    Image, _ = _pil()
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    im = np.asarray(Image.fromarray(img).resize((nw, nh), Image.BILINEAR)) if (nw, nh) != (w, h) else img
    out = np.full((size, size, 3), fill, dtype=np.uint8)
    px, py = (size - nw) // 2, (size - nh) // 2
    out[py:py + nh, px:px + nw] = im
    return out, (r, px, py)


def yolo_input(img_640):
    """Letterboxed RGB uint8 -> (1, 640, 640, 3) INT8: pixel / 255 with zero point -128 is pixel - 128."""
    return (np.asarray(img_640, dtype=np.int16) - 128).astype(np.int8)[None]


def mnist_input(img, size=28, threshold=128):
    Image, _ = _pil()
    g = np.asarray(Image.fromarray(np.asarray(img)).convert("L").resize((size, size), Image.BILINEAR))
    return (g >= threshold).astype(np.int64)[None]


def yolo_detections(out_int8, scale, zero_point, letter, frame=640, conf=0.25):
    """(1, N, 6) INT8 -> [{"class", "name", "score", "box": [x1, y1, x2, y2] in the original image's pixels}]."""
    y = (np.asarray(out_int8)[0].astype(np.float64) - zero_point) * scale
    r, px, py = letter
    dets = []
    for x1, y1, x2, y2, s, c in y:
        if s < conf:
            continue
        cls = int(round(c))
        box = [(x1 * frame - px) / r, (y1 * frame - py) / r, (x2 * frame - px) / r, (y2 * frame - py) / r]
        dets.append({"class": cls, "name": COCO[cls] if 0 <= cls < len(COCO) else str(cls), "score": round(float(s), 3),
                     "box": [round(float(v), 1) for v in box]})
    return sorted(dets, key=lambda d: -d["score"])


def yolo_box_tensors(g):
    """Where a YOLO graph still has fine boxes, or None. An export that keeps boxes (0..1), scores (0..1) and class numbers
    (0..79) in ONE INT8 tensor gives them one scale; the class numbers make it coarse (YOLO26n: 0.306, so a box corner can
    only move in steps of 196 of 640 pixels). The corners are made just before, from fine tensors:
    CONCATENATION(anchor - left_top, right_bottom + anchor, scores). Returns the tensor indices {anchor, lt, rb, scores}."""
    prod = {o: op for op in g.ops for o in op.outputs}
    scale = lambda i: float(np.ravel(g.tensors[i].scale)[0]) if np.size(g.tensors[i].scale) else 0.0   # noqa: E731
    for op in g.ops:
        if op.type != "CONCATENATION" or len(op.inputs) != 3:
            continue
        lo, hi = prod.get(op.inputs[0]), prod.get(op.inputs[1])
        if lo is None or hi is None or lo.type != "SUB" or hi.type != "ADD" or lo.inputs[0] not in hi.inputs:
            continue
        anchor, lt = lo.inputs[0], lo.inputs[1]
        rb = next(i for i in hi.inputs if i != anchor)
        scores = op.inputs[2]
        if scores in prod and prod[scores].type == "QUANTIZE":       # rounded to the coarse scale: take the tensor before
            scores = prod[scores].inputs[0]
        if min(map(scale, (anchor, lt, rb, scores))) > 0 and scale(op.outputs[0]) > 4 * max(map(scale, (anchor, lt, rb, scores))):
            return {"anchor": anchor, "lt": lt, "rb": rb, "scores": scores, "coarse_step": scale(op.outputs[0]), "fine_step": scale(lt)}
    return None


def yolo_fine_detections(g, get, at, letter, frame=640, conf=0.25, top=300):
    """Detections from the fine tensors yolo_box_tensors found: the model's own numbers, before its last rounding. get(i)
    gives tensor i of the run. The same list format as yolo_detections."""
    def real(i):
        t = g.tensors[i]
        v = g.data(i).reshape(t.shape) if t.constant else get(i)
        return (np.asarray(v)[0].astype(np.float64) - int(np.ravel(t.zero_point)[0])) * float(np.ravel(t.scale)[0])
    anchor, lt, rb, s = (real(at[k]) for k in ("anchor", "lt", "rb", "scores"))
    x1y1, x2y2 = np.clip(anchor - lt, 0, 1) * frame, np.clip(rb + anchor, 0, 1) * frame
    r, px, py = letter
    dets = []
    for k in np.argsort(-s, axis=None, kind="stable")[:top]:
        c, n = np.unravel_index(k, s.shape)
        if s[c, n] < conf:
            break
        box = [(x1y1[0, n] - px) / r, (x1y1[1, n] - py) / r, (x2y2[0, n] - px) / r, (x2y2[1, n] - py) / r]
        dets.append({"class": int(c), "name": COCO[c] if c < len(COCO) else str(c), "score": round(float(s[c, n]), 3),
                     "box": [round(float(v), 1) for v in box]})
    return dets


def boxes(g, get, out, letter):
    """The detections of a run. get(i): its tensor i; out: its final INT8 output. From the tensors before the export's coarse last rounding
    where the model has them, else from the output."""
    at, t = yolo_box_tensors(g), g.tensors[g.outputs[0]]
    return yolo_fine_detections(g, get, at, letter) if at else yolo_detections(out, float(np.ravel(t.scale)[0]), int(np.ravel(t.zero_point)[0]), letter)


def draw_detections(img, dets, path):
    Image, ImageDraw = _pil()
    im = Image.fromarray(np.asarray(img, dtype=np.uint8)).convert("RGB")
    d = ImageDraw.Draw(im)
    w = max(2, im.width // 300)
    for k in dets:
        x1, y1, x2, y2 = k["box"]
        d.rectangle([x1, y1, x2, y2], outline=(255, 64, 0), width=w)
        label = f"{k['name']} {k['score']:.2f}"
        tw = 6 * len(label) + 6
        d.rectangle([x1, max(0, y1 - 14), x1 + tw, max(14, y1)], fill=(255, 64, 0))
        d.text((x1 + 3, max(0, y1 - 13)), label, fill=(255, 255, 255))
    im.save(path)
    return path


def save_gray(arr, path, min_size=280):
    """A 2-D map -> PNG scaled to 0..255; small maps enlarged (nearest neighbour, pixels stay sharp)."""
    Image, _ = _pil()
    a = np.asarray(arr, dtype=np.float64)
    a = a - a.min()
    a = (255 * a / a.max()) if a.max() > 0 else a
    im = Image.fromarray(a.astype(np.uint8))
    k = max(1, -(-min_size // max(im.size)))
    if k > 1:
        im = im.resize((im.width * k, im.height * k), Image.NEAREST)
    im.save(path)
    return path


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=1), encoding="utf-8")
    return path


def save_wav(samples, path, rate=16000, scale=None, zero_point=0):
    """A model's output as a 16-bit PCM WAV file (Python's wave module: no extra package).
    Shape: (N,) or (1, N) is mono, (N, C) or (1, N, C) with C <= 8 channels. Values: INT8 with the output's scale and
    zero point -> (q - zp) x scale, as TFLite defines them; float -> clipped to -1..1; other integers -> divided by
    their peak (the file is never silent unless the output is). Returns the path."""
    import wave
    y = np.asarray(samples)
    while y.ndim > 1 and y.shape[0] == 1:
        y = y[0]
    if y.ndim == 1:
        y = y[:, None]
    if y.ndim != 2 or not 1 <= y.shape[1] <= 8 or y.shape[0] < 1:
        raise ValueError(f"not audio-shaped: {list(np.shape(samples))} (a WAV needs (N,), (1, N) or (N, C) with C <= 8)")
    if scale is not None:
        f = (y.astype(np.float64) - zero_point) * float(scale)
    elif np.issubdtype(y.dtype, np.floating):
        f = y.astype(np.float64)
    else:
        peak = float(np.abs(y).max())
        f = y.astype(np.float64) / peak if peak else y.astype(np.float64)
    pcm = np.round(np.clip(f, -1.0, 1.0) * 32767).astype("<i2")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(y.shape[1])
        w.setsampwidth(2)
        w.setframerate(int(rate))
        w.writeframes(pcm.tobytes())
    return path
