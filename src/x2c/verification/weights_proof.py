"""The proof that the weights file gives the team's embedding values, made by x2c flow for people to open. In hardware/, beside the two chip files:

  layer<N>_weights_vs_embedding_values.csv   everything in one table for Excel: the bits of the weights file, dequantized step by step, the layer
                                             computed with them, and every value beside the team's
  proof/PROOF.html                           one page: the answer, one value followed from the file's words to the float, all the values in pictures
  proof/layer<N>_data.npz                    what the check needs: the layer's input, the scales, the team's values
  proof/check_weights.py                     the check itself, a copy of verification/check_weights.py: only Python and numpy, anyone can repeat it

Every number in the table and on the page comes from that check, run on the files as they are in the folder.
"""
import base64
import html
import io
import shutil
from pathlib import Path

import numpy as np

from x2c.verification import check_weights as CW

FOLDER, PAGE, SCRIPT, TABLE = "proof", "PROOF.html", "check_weights.py", "layer{}_weights_vs_embedding_values.csv"
DOTS = 45                                    # values drawn as dots
STEEP = 1.0998                               # SiLU is at most so many times as steep as its input: what it does to a rounding error
CSS = """
:root{color-scheme:light;--page:#f6f6f4;--card:#fff;--ink:#191919;--ink2:#5f5f5f;--line:#e2e2de;--data:#257de0;--good:#006c10;--bad:#b3261e}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--page:#111;--card:#191919;--ink:#efefef;--ink2:#a3a3a3;--line:#363636;--data:#338ced;--good:#4cc963;--bad:#ff8a80}}
@media print{:root{--page:#fff}section,figure,table{break-inside:avoid}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:16px/1.55 system-ui,"Segoe UI",Roboto,sans-serif}
main{max-width:62rem;margin:0 auto;padding:2.5rem 1.25rem 4rem}h1{font-size:1.9rem;line-height:1.2;margin:0 0 .4rem;text-wrap:balance}
h2{font-size:1.2rem;margin:2.6rem 0 .5rem}p,li{max-width:46rem}p{margin:.5rem 0}.sub,figcaption,.note{color:var(--ink2);font-size:.92rem}
code{font:.88em ui-monospace,Consolas,monospace;overflow-wrap:anywhere}pre{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:.8rem 1rem;overflow:auto}
.answer{border-left:5px solid var(--good);background:var(--card);padding:.9rem 1.2rem;margin:1.4rem 0;font-size:1.12rem;border-radius:0 8px 8px 0}.answer.no{border-color:var(--bad)}
.answer b{color:var(--good)}.answer.no b{color:var(--bad)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(12.5rem,1fr));gap:.8rem;margin:1rem 0}.tile{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:.8rem 1rem}
.tile span{display:block;color:var(--ink2);font-size:.88rem}.tile strong{font-size:1.65rem;font-weight:600}
.wide{overflow-x:auto}table{border-collapse:collapse;font-size:.92rem;background:var(--card);margin:.6rem 0}th,td{border:1px solid var(--line);padding:.3rem .55rem;text-align:right;font-variant-numeric:tabular-nums}
td code{white-space:nowrap}th{font-weight:600;color:var(--ink2)}th:first-child,td:first-child{text-align:left}.on{font-weight:700}ol.steps{padding-left:1.3rem}ol.steps>li{margin:.9rem 0;max-width:none}
.two{display:grid;grid-template-columns:repeat(auto-fit,minmax(21rem,1fr));gap:1.2rem}figure{margin:1rem 0;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:1rem}
figure svg{width:100%;height:auto;display:block}figcaption{margin-top:.5rem}svg text{fill:var(--ink2);font:12px system-ui,"Segoe UI",sans-serif}
.maps{display:grid;grid-template-columns:repeat(3,1fr);gap:.6rem}.maps img{width:100%;display:block;border-radius:4px}.maps span{font-size:.88rem;color:var(--ink2)}
summary{cursor:pointer;color:var(--ink2)}
"""


def data_file(g, op, done, layer, it, team, act, picture, path):
    """What check_weights.py needs beside the two chip files' numbers. done: the tensor that the layer's finished values are. `it` has run
    the team's picture. Returns the file's content, the facts and the arrays."""
    o, (Ti, Tw, To) = op.options, (g.tensors[op.inputs[0]], g.tensors[op.inputs[1]], g.tensors[op.outputs[0]])
    if op.type not in ("CONV_2D", "DEPTHWISE_CONV_2D") or tuple(o.get("dilation", (1, 1))) != (1, 1) or act not in ("silu", "none"):
        raise ValueError(f"{op.type} with activation {act}: the stand-alone check does not do this kind of layer")
    x, (Ho, Wo, K), (R, S) = np.asarray(it.get_tensor(op.inputs[0]))[0], To.shape[1:], Tw.shape[1:3]
    pad = [max((n - 1) * s + r - size, 0) // 2 if o["padding"] == "SAME" else 0 for n, s, r, size in zip((Ho, Wo), o["stride"], (R, S), x.shape)]
    d = {"layer": layer, "op": op.index, "activation": act, "picture": picture, "input": x.astype(np.int8), "input_scale": Ti.scale[0], "input_zero": Ti.zero_point[0],
         "weight_scale": np.broadcast_to(np.asarray(Tw.scale, dtype=np.float64), (K,)), "output_scale": To.scale[0], "output_zero": To.zero_point[0], "finished_scale": g.tensors[done].scale[0], "finished_zero": g.tensors[done].zero_point[0],
         "stride": np.asarray(o["stride"]), "pad": np.asarray(pad), "out": np.asarray([Ho, Wo]), "team": team.astype(np.float32), "every_cell": False}
    facts, arrays = CW.check(d, path.parent.parent)
    d["every_cell"] = facts["every_cell"]                              # if it is that sharp now, a later check must be, too
    np.savez_compressed(path, **d, int8_on_the_chip=arrays["finished"].reshape(team.shape).astype(np.int8))
    return d, facts, arrays


def table(path, d, f, a, right):
    """One table with everything, for Excel. Its columns c0, c1, ... are the layer's filters, as in the team's own file; the steps go down:
      RESULT   for each filter: values compared, the largest difference, what one wrong bit would do, match
      PART 1   every step for the middle of the picture: each weight's place in the file, its 16 bits, INT8, scale, float; x input; added up; bias;
               activation; the team's value; the difference
      PART 2   every place of the picture: from the weights, the team's value, the difference
    One header line and equally long rows: filter the column `step` to see one kind of row. right: are the weights the model's (x2c's own check)?"""
    (Ho, Wo), K, shape, first, silu = map(int, d["out"]), a["team"].shape[1], a["shape"], int(d["layer"]) == 1, str(d["activation"]) == "silu"
    what, n = "pixel" if first else "input", int(np.prod(shape))
    p = Ho // 2 * Wo + Wo // 2                                         # PART 1 shows this place, as the page does
    six = lambda v: [f"{x:.6f}" for x in np.round(v, 6) + 0.0]         # (+ 0.0: no -0.000000)                                       # noqa: E731
    row = lambda step, cells, weight="", which="", y="", x="": ",".join([step, str(weight), which, str(y), str(x), *map(str, cells)])       # noqa: E731
    blank, here = [""] * K, {"y": Ho // 2, "x": Wo // 2}
    ours, team = (f"3 from weights{' (after SiLU)' if silu else ''}", "4 embedding value")
    off, least = np.abs(a["ours"] - a["team"]), a["one_wrong_cell"]
    match = lambda k, most: least is not None and most < least[k] / 2 or right and most <= CW.MATCH_STEPS * f["int8_step"]          # noqa: E731  (deeper layers: their inputs were rounded to INT8)
    out = [row("step", [f"c{k}" for k in range(K)], "weight", what, "y", "x"),
           row("RESULT values compared", [Ho * Wo] * K), row("RESULT largest difference", six(off.max(0))),
           *([row("RESULT one wrong bit would give at least", six(least))] if least is not None else []),
           row("RESULT match", ["yes" if match(k, m) else "NO" for k, m in enumerate(off.max(0))]),
           row(f"PART 1: every step for one place of the picture (y {Ho // 2} x {Wo // 2})", blank)]
    group = K * shape[0] // a["inputs"].shape[1]                       # so many filters look at the same channels
    x = np.stack([a["inputs"][p, k // group * shape[0]:(k // group + 1) * shape[0]].ravel() for k in range(K)])
    for i in range(n):
        c, r, s = np.unravel_index(i, shape)
        t = {"weight": i + 1, "which": f"{('red', 'green', 'blue')[c] if first and shape[0] == 3 else f'channel {c}'} row {r + 1} column {s + 1}"}
        bits = ["".join(map(str, b[half])) for b in a["bits"][:, i] for half in (slice(7, None, -1), slice(15, 7, -1))]      # the largest first, as a binary number is written
        out += [row("1 where in the file", [f"load {load} crossbar {xbar} row {r} columns {col}-{col + 15}" for load, xbar, r, col in a["where"][:, i]], **t),
                row("1 bits (plus - minus)", [f"{u} - {v}" for u, v in zip(bits[::2], bits[1::2])], **t),
                row("1 INT8 weight", a["weights_int8"][:, i], **t),
                row("2 scale", [f"{v:.9f}" for v in d["weight_scale"]], **t),
                row("2 float weight (dequantized)", six(a["weights"][:, i]), **t),
                row(f"3 {what}", six(x[:, i]), **t, **here),
                row(f"3 weight x {what}", six(a["weights"][:, i] * x[:, i]), **t, **here)]
    out += [row(step, six(v[p] if v.ndim == 2 else v), **here) for step, v in (
        ("3 all added up", a["before"] - a["bias"]), ("3 bias", a["bias"]), ("3 added up + bias", a["before"]), (ours, a["ours"]), (team, a["team"]), ("4 difference", off))]
    out.append(row(f"PART 2: all {Ho * Wo} places of the picture", blank))
    line, kinds = ",".join(["%.6f"] * K), [(step, (np.round(v, 6) + 0.0).tolist()) for step, v in ((ours, a["ours"]), (team, a["team"]), ("4 difference", off))]
    out += [f"{step},,,{q // Wo},{q % Wo},{line % tuple(v[q])}" for q in range(Ho * Wo) for step, v in kinds]
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- the pictures
def _n(v, form="g"):
    return f"{v:{form}}".replace("-", "−")


def _ticks(lo, hi, n=6):
    step = 10 ** np.floor(np.log10((hi - lo) / n))
    step *= next(m for m in (1, 2, 5, 10) if (hi - lo) / (m * step) <= n)
    return [round(v * step, 10) for v in range(int(np.ceil(lo / step - 1e-9)), int(np.floor(hi / step + 1e-9)) + 1)]


def _frame(xs, ys, x_name, y_name, px, py, y_unit=""):
    out = [f'<line x1="56" x2="448" y1="{py(v):.1f}" y2="{py(v):.1f}" stroke="var(--line)"/><text x="50" y="{py(v) + 4:.1f}" text-anchor="end">{_n(v)}{y_unit}</text>' for v in ys]
    out += [f'<text x="{px(v):.1f}" y="296" text-anchor="middle">{_n(v)}</text>' for v in xs]
    return out + [f'<text x="252" y="318" text-anchor="middle">{x_name}</text>', f'<text x="56" y="14">{y_name}</text>']


def scatter(team, ours):
    """45 of the values, evenly over their range: the team's to the right, the file's upwards."""
    t, v = team.ravel(), ours.ravel()
    order = np.argsort(t)
    pick = np.unique(order[np.clip(np.searchsorted(t[order], np.linspace(t.min(), t.max(), DOTS)), 0, len(t) - 1)])
    lo, hi = min(t.min(), v.min()), max(t.max(), v.max())
    px, py = (lambda x: 56 + (x - lo) / (hi - lo) * 392), (lambda y: 280 - (y - lo) / (hi - lo) * 254)
    ticks = _ticks(lo, hi)
    same = f'<line x1="{px(lo):.1f}" y1="{py(lo):.1f}" x2="{px(hi):.1f}" y2="{py(hi):.1f}" stroke="var(--ink2)" stroke-width="1.5" stroke-dasharray="6 4"/>'
    dots = [f'<circle cx="{px(t[i]):.1f}" cy="{py(v[i]):.1f}" r="4" fill="var(--data)" stroke="var(--card)" stroke-width="1.5"><title>team {t[i]:.4f}, weights file {v[i]:.4f}</title></circle>' for i in pick]
    return (f'<svg viewBox="0 0 460 326" role="img" aria-label="{DOTS} values: the weights file\'s against the team\'s">'
            + "".join(_frame(ticks, ticks, "the team's embedding value", "from the weights file", px, py)) + same + "".join(dots) + "</svg>")


def histogram(off, most):
    """off: how far each value is off after the rounding to INT8, in steps. most: what the rounding alone can do, or None."""
    edge = max(0.6, np.ceil(np.abs(off).max() * 10) / 10)
    share, edges = np.histogram(off, bins=np.linspace(-edge, edge, 25))
    share = share / off.size * 100
    top = _ticks(0, share.max() * 1.15, 5)
    px, py = (lambda x: 56 + (x + edge) / (2 * edge) * 392), (lambda y: 280 - y / (share.max() * 1.15) * 236)
    bars = []
    for s, a, b in zip(share, edges, edges[1:]):
        x, w, y = px(a) + 1, px(b) - px(a) - 2, py(s)
        r = min(4, 280 - y)
        bars.append(f'<path d="M{x:.1f} 280V{y + r:.1f}q0 -{r:.1f} {r:.1f} -{r:.1f}h{w - 2 * r:.1f}q{r:.1f} 0 {r:.1f} {r:.1f}V280z" fill="var(--data)"><title>{_n(a, ".2f")} to {_n(b, ".2f")} of a step: {s:.2f} % of the values</title></path>')
    lines = [f'<line x1="{px(s * most):.1f}" x2="{px(s * most):.1f}" y1="34" y2="280" stroke="var(--ink2)" stroke-width="1.5" stroke-dasharray="6 4"/>'
             f'<text x="{px(s * most) - s * 5:.1f}" y="44" text-anchor="{"end" if s > 0 else "start"}">{_n(s * most, ".2f")}</text>' for s in (-1, 1)] if most else []
    return ('<svg viewBox="0 0 460 326" role="img" aria-label="How far the values are off after the rounding to INT8">'
            + "".join(_frame(_ticks(-edge, edge, 8), top, "difference in INT8 steps", "share of the values", px, py, " %")) + "".join(lines) + "".join(bars) + "</svg>")


def _png(v, lo, hi):
    from PIL import Image
    f = io.BytesIO()
    Image.fromarray(np.clip((v - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)).save(f, "PNG")
    return "data:image/png;base64," + base64.b64encode(f.getvalue()).decode()


def maps(d, a, count=2):
    """The filters that answer most over the whole picture: the team's, the file's, the difference (mid grey = none, black or white = one INT8 step)."""
    out, step = ['<span>The team\'s values</span><span>From the weights file</span><span>Difference</span>'], float(d["output_scale"])
    for k in np.argsort(-np.median(a["team"], 0))[:count]:
        t, v = (a[n][:, k].reshape(d["out"]) for n in ("team", "ours"))
        ends = t.min(), max(np.percentile(t, 99.5), t.min() + 1e-9)
        out += [f'<img src="{_png(*p)}" alt="filter {k}: {what}">' for p, what in (((t, *ends), "the team's values"), ((v, *ends), "from the weights file"), ((v - t, -step, step), "the difference"))]
    return '<div class="maps">' + "".join(out) + "</div>"


# ---------------------------------------------------------------- the page
def one_value(d, a):
    """One value from the file's words to the float: the middle of the picture, the filter that answers strongest there."""
    Ho, Wo = d["out"]
    p = Ho // 2 * Wo + Wo // 2
    k = int(np.argmax(a["team"][p]))
    i = int(np.argmax(np.abs(a["weights_int8"][k])))                    # its largest weight, taken apart into cells
    bits, words, w8, scale = a["bits"][k, i], a["wrote"][k, i], a["weights_int8"][k], float(d["weight_scale"][k])
    row = lambda name, s: f"<tr><td>{name}</td>" + "".join(s) + "</tr>"                                                                      # noqa: E731
    half = lambda h, sign: ('<div class="wide"><table>' + row("counts", [f"<th>{sign}{1 << b}</th>" for b in range(8)]) + row("cell", [f'<td class="{"on" if bits[h + b] else ""}">{bits[h + b]}</td>' for b in range(8)])     # noqa: E731
                            + row("the file's word", [f"<td><code>{a['words'][words[h + b]]:08X}</code></td>" for b in range(8)]) + "</table></div>")
    parts = [f"{'+' if c > 0 else '−'}{abs(c)}" for b, c in zip(bits, CW.COUNTS) if b]
    x, w = a["inputs"].reshape(len(a["inputs"]), -1)[p], a["weights"][k]
    v, act = a["before"][p, k], str(d["activation"])
    pixels = "pixels (0 to 1)" if int(d["layer"]) == 1 else "inputs"
    table = "".join(f"<tr><td>{n + 1}</td><td>{_n(x[n], '.4f')}</td><td>{_n(w8[n], 'd')}</td><td>{_n(w[n], '.4f')}</td><td>{_n(x[n] * w[n], '.4f')}</td></tr>" for n in range(len(w))) if len(x) == len(w) <= 60 else ""
    q, t, ours, last = int(a["int8"][p, k]), a["team"][p, k], a["ours"][p, k], int(a["finished"][p, k])
    real = lambda q, zero, scale: f"({_n(q, 'd')} {'+' if zero <= 0 else '−'} {abs(int(zero))}) × {float(scale):.4f} = {_n((q - int(zero)) * float(scale), '.4f')}"                 # noqa: E731
    return (f'<p>As an example, the middle of the picture (row {Ho // 2}, column {Wo // 2} of the layer\'s output) and filter {k}, the one that answers strongest there.</p><ol class="steps">'
            f'<li><b>The file sets cells to 0 or 1.</b> These 16 cells of the crossbar are one weight (number {i + 1} of the filter\'s {len(w8)}):{half(0, "+")}{half(8, "−")}</li>'
            f'<li><b>The cells are the INT8 weight.</b> {" ".join(parts) or "0"} = <b>{_n(w8[i], "d")}</b></li>'
            f'<li><b>Back to a float.</b> {_n(w8[i], "d")} × the filter\'s scale {scale:.6f} = <b>{_n(w[i], ".4f")}</b></li>'
            f'<li><b>Multiply and add</b>, as the crossbar does: the {len(w8)} {pixels} under the filter × its {len(w8)} float weights, added up, plus the bias {_n(a["bias"][k], ".4f")} = <b>{_n(v, ".4f")}</b>'
            + (f'<details><summary>All {len(w8)} of them</summary><div class="wide"><table><tr><th>number</th><th>input</th><th>INT8 weight</th><th>float weight</th><th>input × weight</th></tr>{table}</table></div></details>' if table else "") + "</li>"
            + (f'<li><b>SiLU</b>, the activation that is in the team\'s values, too: <b>{_n(ours, ".4f")}</b></li>' if act == "silu" else "")
            + f'<li><b>The team\'s embedding value</b> at this place: <b>{_n(t, ".4f")}</b>. Difference: {abs(ours - t):.6f}</li>'
            f'<li><b>On the chip</b> there is only INT8. The sum is rounded to {_n(q, "d")}, which stands for {real(q, d["output_zero"], d["output_scale"])}. '
            + (f"SiLU comes from a table and is INT8, too: {_n(last, 'd')}, which stands for {real(last, d['finished_zero'], d['finished_scale'])}. " if act == "silu" else "")
            + f"Difference to the team's value: {abs(a['given'][p, k] - t):.4f}</li></ol>")


def layer_part(d, f, a, file):
    n, step, exact, chip = f["layer"], f["int8_step"], f["exact"], f["chip"]
    most = 0.5 * (STEEP if d["activation"] == "silu" else 1) if n == 1 else None                   # deeper layers get rounded inputs: more is normal there
    near = not f["ok"] and f["as_tflite"]                                                         # deep in the model: the INT8 model itself is that far from the floats
    said = (f"The largest difference is <b>{exact['largest']:.4f}</b>; the values go up to {f['largest_value']:.1f}." if f["every_cell"] else
            f"After the rounding to INT8 the largest difference is <b>{chip['largest_in_steps']:.2f} of one INT8 step</b>.")
    noticed = f"{f['cells']:,} of {f['cells']:,}" if f["every_cell"] else "not every one" if f["one_wrong_cell"] is not None else "not tried"
    sharp = (f"Each of the {f['cells']:,} cells ({f['weights']} weights × 16) was made wrong once, a 0 for a 1 or a 1 for a 0. Every time some value was then off by at least {f['one_wrong_cell']:.4f}. "
             f"That is {f['one_wrong_cell'] / max(exact['largest'], 1e-9):,.0f} times the largest difference there is now, so no single wrong cell can hide in this layer." if f["every_cell"] else
             f"Not every single wrong cell: one can change the values by as little as {f['one_wrong_cell']:.4f}, and they are {exact['largest']:.4f} off already. The comparison with the model file below sees every one." if f["one_wrong_cell"] is not None else
             "This layer has too many cells to make each one wrong once. The comparison with the model file below sees every one.")
    return (f'<h2>Layer {n}</h2><p class="{"answer" if f["ok"] or near else "answer no"}"><b>{"✓ Right." if f["ok"] else "✓ The file is right." if near else "✗ Wrong."}</b> '
            + (f"The weights file gives the team's embedding values, all {f['values']:,} of them. {said}" if f["ok"] else
               f"It gives exactly the INT8 model's values. The team's floats are further away here ({chip['largest_in_steps']:.2f} INT8 steps, correlation {chip['corr']:.4f}), because this layer's inputs were already rounded to INT8 in the layers before it." if near else
               f"These are not the team's embedding values. The largest difference is {exact['largest']:.4f}; after the rounding to INT8 it is {chip['largest_in_steps']:.2f} INT8 steps.") + "</p>"
            '<div class="tiles">' + "".join(f'<div class="tile"><span>{k}</span><strong>{v}</strong></div>' for k, v in (
                ("Values compared", f"{f['values']:,}"), ("Largest difference", f"{exact['largest']:.4f}"), ("Correlation", f"{exact['corr']:.6f}"), ("Single wrong cells it notices", noticed))) + "</div>"
            f"<p>The team's values: <code>{html.escape(file)}</code>, the layer's output as floats for the picture {html.escape(str(d['picture']))}"
            + (", after SiLU" if d["activation"] == "silu" else "") + ". The file's weights got the same picture.</p>"
            f"<h2>One value, from the file's bits to the float</h2>{one_value(d, a)}"
            f'<h2>All the values</h2><div class="two"><figure>{scatter(a["team"], a["ours"])}<figcaption>{DOTS} of the {f["values"]:,} values, spread over their whole range. On the dashed line both are the same.</figcaption></figure>'
            f'<figure>{histogram(((a["rounded"] - a["team"]) / step).ravel(), most)}<figcaption>With the sum rounded to INT8, as on the chip. One step is {step:.4f}.'
            + (f" The dashed lines: the most that rounding alone can do (half a step, {most:.2f} after SiLU)." if most else "") + "</figcaption></figure></div>"
            f'<figure>{maps(d, a)}<figcaption>Two of the {a["team"].shape[1]} filters over the whole picture. In the difference, mid grey is none; black or white would be one INT8 step.</figcaption></figure>'
            "<h2>Why there is a difference on the chip</h2>"
            f"<p>The team's values are floats, the chip's are INT8. It rounds the sum to steps of {step:.4f}: that moves a value by up to half a step"
            + (f" ({most:.2f} of a step after SiLU)" if most and most > 0.5 else "") + f". The largest difference is then {chip['largest']:.4f}, <b>{chip['largest_in_steps']:.2f} of a step</b>, correlation {chip['corr']:.5f}. "
            + (f"SiLU then comes from an INT8 table, which rounds again: the chip's finished values are off by at most <b>{f['finished']['largest']:.4f}</b>. " if d["activation"] == "silu" else "")
            + (f"Without any rounding it is {exact['largest']:.4f}, so the weights are not the reason.</p>" if f["every_cell"] else "</p>")
            + f"<h2>Would it notice a mistake?</h2><p>{sharp}</p>")


def page(name, made, sha, parts, rows, failed):
    """parts: [(facts, the layer's part of the page)]. With more than 3 layers only the first and the two worst are shown in full."""
    facts = [f for f, _ in parts]
    good, layers = all(f["ok"] or f["as_tflite"] for f in facts) and not failed, len(parts)
    full = parts if layers <= 3 else [parts[0], *sorted(parts[1:], key=lambda p: -p[0]["chip"]["largest_in_steps"])[:2]]
    given = "" if layers < 2 else ('<h2>The layers the team gave values for</h2><div class="wide"><table><tr><th>Layer</th><th>Values</th><th>Largest difference as floats</th><th>After the rounding, in INT8 steps</th><th>Correlation</th><th>Answer</th></tr>'
             + "".join(f"<tr><td>{f['layer']}</td><td>{f['values']:,}</td><td>{f['exact']['largest']:.4f}</td><td>{f['chip']['largest_in_steps']:.2f}</td><td>{f['chip']['corr']:.5f}</td><td>{'right' if f['ok'] else 'the file is right, the INT8 model is further away' if f['as_tflite'] else 'WRONG'}</td></tr>" for f in facts)
             + "</table></div>" + (f"<p>In full below: layer {', '.join(str(f['layer']) for f, _ in full)}.</p>" if len(full) < layers else ""))
    seen, total = sum(f["weights"] for f in facts), sum(r["weights"] for r in rows)
    wrong, differ, values = sum(r["weights_wrong"] for r in rows), sum(r["differ"] for r in rows), sum(r["values"] for r in rows)
    title = "Proof: the weights file gives the team's embedding values" if good else "NOT proved: the weights file against the team's embedding values"
    which = ", ".join(str(f["layer"]) for f in facts) or "(none)"
    table = "".join(f"<tr><td>{r['layer']} {html.escape(r['name'])}</td><td>{r['weights']:,}</td><td>{r['weights'] - r['weights_wrong']:,}</td><td>{r['values']:,}</td><td>{r['values'] - r['differ']:,}</td></tr>" for r in rows)
    return ("<!doctype html>\n" + f'<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Weights file proof: {html.escape(name)}</title><style>{CSS}</style></head><body><main>'
            f"<h1>{title}</h1>"
            f'<p class="sub">Model {html.escape(name)}. File <code>2_crossbar_weights.bin</code>, SHA-256 <code>{sha}</code>. Made by {html.escape(made)}.</p>'
            "<p>The weights were read back out of the file, bit by bit, turned into floats again, and used to compute the layer. The result was compared with the values the team gave, one by one.</p>"
            + given + "".join(text for _, text in full) + "".join(f'<p class="answer no"><b>✗ Not checked.</b> {html.escape(t)}</p>' for t in failed)
            + f"<h2>What this proves, and what it does not</h2><p>The team gave the values of layer {which} only. {'It uses' if layers == 1 else 'They use'} {seen:,} of the file's {total:,} weights. The whole file, all {len(rows)} layers, is checked in another way:</p>"
            f"<ul><li>every weight in the file against the model file (<code>.tflite</code>): <b>{total - wrong:,} of {total:,}</b> right</li>"
            f"<li>every layer's output, computed with the file's weights, against TFLite: <b>{values - differ:,} of {values:,}</b> INT8 values the same, so the floats they stand for are the same, too</li></ul>"
            f'<details><summary>All {len(rows)} layers</summary><div class="wide"><table><tr><th>Layer</th><th>Weights</th><th>Right in the file</th><th>Output values</th><th>The same as TFLite</th></tr>{table}</table></div></details>'
            f"<p>To check another layer against the team's values: put them into <code>config/embeddings/{html.escape(name)}_layer&lt;N&gt;.npy</code> (N counts from 0). The next run adds the layer to this page.</p>"
            "<p>This is a check of the file by calculation. What the real crossbar cells hold after writing shows only on the chip.</p>"
            f"<h2>Repeat it yourself</h2><p>The check is one small file, <code>{SCRIPT}</code>. It needs only Python and numpy and reads the weights file directly:</p><pre><code>python3 {SCRIPT}</code></pre>"
            f'<p class="note">Every step and every value in one table for Excel: <code>{html.escape(TABLE.format("<N>"))}</code>, in the folder above this one. '
            "What the check starts from: <code>layer&lt;N&gt;_data.npz</code>.</p></main></body></html>\n")


def write(folder, g, name, given, it, rows, made, sha):
    """given: [{"layer", "op", "done", "file", "picture", "activation", "team"}], the team's values. rows: every_layer's. Returns {layer: facts, or {"error": why}}."""
    out, parts, failed = Path(folder) / FOLDER, [], []
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    shutil.copyfile(CW.__file__, out / SCRIPT)
    facts = {}
    for e in given:
        try:
            d, f, a = data_file(g, e["op"], e["done"], e["layer"], it, e["team"], e["activation"], e["picture"], out / f"layer{e['layer']}_data.npz")
            r = rows[e["layer"] - 1]
            f["ok"] &= r["weights_wrong"] == 0                         # a wrong weight is wrong, however little it changes
            table(Path(folder) / TABLE.format(e["layer"]), d, f, a, r["weights_wrong"] == 0)
            f["as_tflite"] = e["layer"] > 1 and r["weights_wrong"] == r["differ"] == 0
            parts.append((f, layer_part(d, f, a, e["file"])))
            facts[e["layer"]] = f
        except Exception as x:                                         # said on the page and in CHECKS.md; it must not stop the run
            facts[e["layer"]] = {"error": f"{type(x).__name__}: {str(x)[:200]}"}
            failed.append(f"Layer {e['layer']}: {facts[e['layer']]['error']}")
    (out / PAGE).write_text(page(name, made, sha, parts, rows, failed), encoding="utf-8")
    return facts
