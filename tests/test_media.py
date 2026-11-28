"""Real files in and out (src/x2c/media.py): letterboxing and mapping boxes back, the INT8 YOLO input, decoding the
(1, N, 6) output, the MNIST input, pictures written. Needs Pillow (uv run --with pillow pytest tests/test_media.py)."""
import json

import numpy as np
import pytest

PIL = pytest.importorskip("PIL")
from x2c import media  # noqa: E402


def test_letterbox_keeps_the_aspect_ratio_and_boxes_map_back():
    img = np.zeros((600, 800, 3), dtype=np.uint8)
    img[150:450, 200:600] = 255                                                  # a white box in the original
    boxed, (r, px, py) = media.letterbox(img, 640)
    assert boxed.shape == (640, 640, 3) and r == 0.8 and (px, py) == (0, 80)
    assert boxed[0, 0, 0] == 114 and boxed[320, 320, 0] == 255                   # grey padding, the box inside
    ys, xs = np.nonzero(boxed[:, :, 0] == 255)
    frame_box = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]) / 640.0
    # an output row that says "that box, score 0.9, class 5" decodes back to the original pixels
    scale, zp = 0.04, -128                                                       # class 5 must fit in INT8 too
    q = np.round(np.r_[frame_box, 0.88, 5] / scale + zp).astype(np.int8)
    dets = media.yolo_detections(q[None, None], scale, zp, (r, px, py))
    assert dets[0]["name"] == "bus" and dets[0]["score"] == 0.88
    assert np.allclose(dets[0]["box"], [200, 150, 600, 450], atol=0.04 * 640 / r)   # within one output step


def test_low_scores_are_dropped_and_the_order_is_by_score():
    rows = np.array([[0, 0, .5, .5, .3, 0], [0, 0, .5, .5, .9, 2], [0, 0, .5, .5, .1, 1]])
    q = np.round(rows / 0.01 - 128).astype(np.int8)[None]
    dets = media.yolo_detections(q, 0.01, -128, (1.0, 0, 0))
    assert [d["name"] for d in dets] == ["car", "person"]


def test_yolo_input_is_pixel_minus_128():
    img = np.array([[[0, 128, 255]]], dtype=np.uint8)
    assert media.yolo_input(img).tolist() == [[[[-128, 0, 127]]]]


def test_mnist_input_is_binary_28x28():
    img = np.zeros((56, 56, 3), dtype=np.uint8)
    img[10:40, 10:40] = 255
    x = media.mnist_input(img)
    assert x.shape == (1, 28, 28) and set(np.unique(x)) <= {0, 1} and x.sum() > 100


def test_pictures_are_written(tmp_path):
    media.save_gray(np.arange(28 * 28).reshape(28, 28), tmp_path / "m.png")
    im = PIL.Image.open(tmp_path / "m.png")
    assert im.size == (280, 280)                                                 # small maps enlarged
    img = np.zeros((100, 120, 3), dtype=np.uint8)
    media.draw_detections(img, [{"name": "bus", "score": 0.9, "box": [10, 20, 60, 80]}], tmp_path / "r.png")
    assert PIL.Image.open(tmp_path / "r.png").size == (120, 100)
    media.save_json([{"a": 1}], tmp_path / "d.json")
    assert json.loads((tmp_path / "d.json").read_text()) == [{"a": 1}]


def test_bmsemi_channel_text_files_load_as_one_image(tmp_path):
    for c, v in zip("RGB", (10, 20, 30)):
        (tmp_path / f"bus_{c}_channel_4x4.txt").write_text("\n".join(" ".join([str(v)] * 4) for _ in range(4)))
    img = media.load_image(tmp_path / "bus_G_channel_4x4.txt")
    assert img.shape == (4, 4, 3) and img[0, 0].tolist() == [10, 20, 30]


# ---------------------------------------------------------------- exact values (mutation testing found these gaps)
def test_an_image_whose_name_looks_like_a_channel_file_but_is_a_png(tmp_path):
    p = tmp_path / "bus_R_channel.png"
    PIL.Image.fromarray(np.full((4, 5, 3), 9, np.uint8)).save(p)
    assert media.load_image(p).shape == (4, 5, 3)


@pytest.mark.parametrize("h,w,r,px,py,nw,nh", [(200, 300, 640 / 300, 0, 106, 640, 427),
                                               (300, 100, 640 / 300, 213, 0, 213, 640),
                                               (640, 640, 1.0, 0, 0, 640, 640)])
def test_letterbox_scale_and_padding_exactly(h, w, r, px, py, nw, nh):
    img = np.full((h, w, 3), 200, np.uint8)
    out, (r2, px2, py2) = media.letterbox(img, 640)
    assert (r2, px2, py2) == (r, px, py)
    inside = out[:, :, 0] == 200
    ys, xs = np.nonzero(inside)
    assert (xs.min(), ys.min(), xs.max() + 1 - xs.min(), ys.max() + 1 - ys.min()) == (px, py, nw, nh)
    assert inside.sum() == nw * nh and (out[~inside] == 114).all()


def test_mnist_threshold_is_inclusive():
    assert media.mnist_input(np.full((28, 28), 128, np.uint8)).sum() == 28 * 28
    assert media.mnist_input(np.full((28, 28), 127, np.uint8)).sum() == 0
    assert media.mnist_input(np.full((28, 28), 200, np.uint8), threshold=201).sum() == 0


def test_detection_decoding_exact_numbers():
    zp, scale = -100, 0.01
    rows = np.array([[10, 20, 30, 40, 25, 1], [0, 0, 100, 100, 24, 7], [50, 60, 70, 80, 90, 2]]) / 100
    rows[:, 5] *= 100                                                 # the class column is a plain number
    q = (np.round(rows / scale) + zp).astype(np.int8)[None]
    dets = media.yolo_detections(q, scale, zp, (0.5, 10, 20), frame=100, conf=0.25)
    assert [d["score"] for d in dets] == [0.9, 0.25]                    # a score of exactly conf is kept
    assert dets[0] == {"class": 2, "name": "car", "score": 0.9, "box": [80.0, 80.0, 120.0, 120.0]}
    assert dets[1] == {"class": 1, "name": "bicycle", "score": 0.25, "box": [0.0, 0.0, 40.0, 40.0]}
    past = media.yolo_detections(np.array([[[0, 0, 0, 0, 1, 80]]], np.int8), 1.0, 0, (1.0, 0, 0), conf=0.5)
    assert past[0]["name"] == "80"                                    # past the last COCO class: the number
    one = media.yolo_detections(np.array([[[0, 0, 0, 0, 1, 79]]], np.int8), 1.0, 0, (1.0, 0, 0), conf=0.5)
    assert one[0]["name"] == "toothbrush" and one[0]["score"] == 1.0  # the last COCO class
    neg = media.yolo_detections(np.array([[[0, 0, 0, 0, 1, -1]]], np.int8), 1.0, 0, (1.0, 0, 0), conf=0.5)
    assert neg[0]["name"] == "-1"


def test_box_outline_width_and_colour(tmp_path):
    img = np.zeros((300, 900, 3), np.uint8)
    p = media.draw_detections(img, [{"name": "car", "score": 0.5, "box": [100, 100, 400, 250]}], tmp_path / "r.png")
    a = np.asarray(PIL.Image.open(p).convert("RGB"))
    orange, black = [255, 64, 0], [0, 0, 0]
    w = 900 // 300                                                    # 3 pixels wide on a 900-wide picture
    for x in range(100, 100 + w):
        assert a[180, x].tolist() == orange
    assert a[180, 100 + w].tolist() == black and a[180, 99].tolist() == black
    for y in range(250 - w + 1, 251):
        assert a[y, 250].tolist() == orange
    assert a[251, 250].tolist() == black and a[250 - w, 250].tolist() == black
    assert a[200, 250].tolist() == black                              # not filled
    tw = 6 * len("car 0.50") + 6                                      # the label: 14 high above the box, tw wide
    assert a[86, 100].tolist() == orange and a[99, 100 + tw].tolist() == orange
    assert a[86, 101 + tw].tolist() == black and a[85, 100].tolist() == black
    light = np.nonzero((a[80:100, :, 1] > 100) & (a[80:100, :, 2] > 100))   # the near-white text
    assert light[1].min() == 103 and light[0].min() + 80 >= 87 and light[1].max() < 100 + tw
    small = media.draw_detections(np.zeros((50, 60, 3), np.uint8), [], tmp_path / "s.png")
    assert np.asarray(PIL.Image.open(small)).sum() == 0


def test_save_gray_scaling_and_enlarging(tmp_path):
    a = np.asarray(PIL.Image.open(media.save_gray(np.array([[-5, 0, 5.0]]), tmp_path / "a.png", min_size=3)))
    assert a.tolist() == [[0, 127, 255]]
    c = np.asarray(PIL.Image.open(media.save_gray(np.full((2, 2), 7.0), tmp_path / "c.png", min_size=2)))
    assert c.tolist() == [[0, 0], [0, 0]]
    big = PIL.Image.open(media.save_gray(np.eye(10, 20), tmp_path / "b.png", min_size=280))
    assert big.size == (280, 140)                                     # 20 wide -> k = 14
    e = np.asarray(big)
    assert e[0, :14].tolist() == [255] * 14 and e[0, 14] == 0 and e[13, 0] == 255 and e[14, 0] == 0
    assert PIL.Image.open(media.save_gray(np.eye(10, 20), tmp_path / "d.png", min_size=20)).size == (20, 10)
    assert PIL.Image.open(media.save_gray(np.eye(10, 20), tmp_path / "e.png", min_size=21)).size == (40, 20)


def test_save_json_layout(tmp_path):
    p = media.save_json({"a": [1, 2]}, tmp_path / "o.json")
    assert p.read_text(encoding="utf-8") == '{\n "a": [\n  1,\n  2\n ]\n}'


def test_scores_keep_3_digits_and_boxes_1():
    q = np.array([[[10, 20, 31, 47, 100, 2]]], np.int8)
    d = media.yolo_detections(q, 0.001234, 0, (0.3, 0, 0), frame=100, conf=0.1)[0]
    assert d["score"] == 0.123                                       # 0.1234 -> 3 digits
    assert d["box"] == [4.1, 8.2, 12.8, 19.3]                          # 1.234 / 0.3 = 4.113 -> 4.1, ...


@pytest.mark.parametrize("width,w", [(400, 2), (897, 2), (900, 3), (1500, 5)])
def test_outline_width_follows_the_picture_width(tmp_path, width, w):
    img = np.zeros((200, width, 3), np.uint8)
    p = media.draw_detections(img, [{"name": "car", "score": 0.5, "box": [100, 100, 300, 190]}], tmp_path / "w.png")
    a = np.asarray(PIL.Image.open(p).convert("RGB"))
    row = (a[150, 90:130] == [255, 64, 0]).all(axis=1)
    assert row.sum() == w and row[10:10 + w].all()


def test_a_flat_map_is_saved_black_without_dividing_by_zero(tmp_path):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = media.save_gray(np.full((3, 3), -4.0), tmp_path / "f.png", min_size=3)
    assert np.asarray(PIL.Image.open(p)).tolist() == [[0] * 3] * 3


def test_a_box_at_the_top_keeps_its_label_inside_the_picture(tmp_path):
    img = np.zeros((100, 300, 3), np.uint8)
    p = media.draw_detections(img, [{"name": "dog", "score": 0.7, "box": [20, 5, 250, 90]}], tmp_path / "t.png")
    a = np.asarray(PIL.Image.open(p).convert("RGB"))
    tw = 6 * len("dog 0.70") + 6
    col = (a[:, 20 + tw - 1] == [255, 64, 0]).all(axis=1)             # inside the label, inside the box's width
    assert col[0:15].all() and not col[15]                            # the label: rows 0..14 (pushed down to fit)


# ---------------------------------------------------------------- audio out
def _read_wav(p):
    import wave
    with wave.open(str(p), "rb") as w:
        frames = np.frombuffer(w.readframes(w.getnframes()), "<i2")
        return w.getframerate(), w.getnchannels(), w.getsampwidth(), frames.reshape(-1, w.getnchannels())


def test_wav_from_an_int8_output_uses_its_scale_and_zero_point(tmp_path):
    q = np.array([[-128, -3, 5, 13, 127]], np.int8)                       # (1, N): mono
    p = media.save_wav(q, tmp_path / "a.wav", rate=22050, scale=0.125, zero_point=5)
    rate, ch, width, f = _read_wav(p)
    assert (rate, ch, width) == (22050, 1, 2)
    want = np.round(np.clip((q[0].astype(float) - 5) * 0.125, -1, 1) * 32767)
    assert f[:, 0].tolist() == want.tolist() == [-32767, -32767, 0, 32767, 32767]


def test_wav_from_floats_ints_and_channels(tmp_path):
    _, _, _, f = _read_wav(media.save_wav(np.array([0.5, -0.25, 2.0, -3.0]), tmp_path / "f.wav"))
    assert f[:, 0].tolist() == [16384, -8192, 32767, -32767]              # clipped to -1..1
    _, _, _, f = _read_wav(media.save_wav(np.array([100, -400, 200]), tmp_path / "i.wav"))
    assert f[:, 0].tolist() == [8192, -32767, 16384]                       # divided by the peak, 400
    _, _, _, f = _read_wav(media.save_wav(np.zeros(4, np.int32), tmp_path / "z.wav"))
    assert f[:, 0].tolist() == [0, 0, 0, 0]
    rate, ch, _, f = _read_wav(media.save_wav(np.array([[[0.0, 1.0], [0.5, -0.5]]]), tmp_path / "s.wav", rate=8000))
    assert (rate, ch, f.tolist()) == (8000, 2, [[0, 32767], [16384, -16384]])


@pytest.mark.parametrize("shape", [(2, 3, 4), (1, 10, 9), (0,), (4, 0)])
def test_wav_refuses_outputs_that_are_not_audio(tmp_path, shape):
    with pytest.raises(ValueError, match="not audio-shaped"):
        media.save_wav(np.zeros(shape), tmp_path / "x.wav")
    assert not (tmp_path / "x.wav").exists()


def test_run_writes_a_wav_or_says_why_not(tmp_path):
    from x2c.commands import run as R
    p = R.wav_output(np.array([[1, -2, 3]], np.int8), tmp_path, 16000, {"scale": [0.25], "zero_point": [0]})
    assert _read_wav(p)[3][:, 0].tolist() == [8192, -16384, 24575]
    with pytest.raises(SystemExit, match="--wav: the output is not audio-shaped"):
        R.wav_output(np.zeros((1, 28, 28)), tmp_path, 16000)


def test_wav_lengths_and_channel_limits(tmp_path):
    clip = np.sin(np.arange(1000) / 7.0)                                  # a real clip: 1000 samples, mono
    rate, ch, _, f = _read_wav(media.save_wav(clip[None], tmp_path / "c.wav"))
    assert (ch, len(f)) == (1, 1000) and f[:, 0].tolist() == np.round(clip * 32767).astype(int).tolist()
    _, ch, _, f = _read_wav(media.save_wav(np.array([0.5]), tmp_path / "one.wav"))
    assert (ch, f.tolist()) == (1, [[16384]])                              # a single sample is still a WAV
    _, ch, _, f = _read_wav(media.save_wav(np.zeros((300, 8)), tmp_path / "eight.wav"))
    assert (ch, len(f)) == (8, 300)                                        # 8 channels: the most allowed
