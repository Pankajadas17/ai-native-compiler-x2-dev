"""x2c run: a deployed model on any input, the bytes made per input at run time, from the bundle's files alone.
The test input must match expected.npz; a new input must match the 4-bit replay of the bundle (an independent route)."""
import numpy as np
import pytest

from x2c.commands import deploy as D
from x2c.commands import package as P
from x2c.commands import run as R

MNIST = ["--workload", "mnist", "--ir", "tests/fixtures/ir_public/edge5x5.json", "--synthetic"]


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    d = tmp_path_factory.mktemp("bundle")
    assert D.main([*MNIST, "--out", str(d)]) == 0
    assert P.main([*MNIST, "--out", str(d / "chip_program")]) == 0
    return d


def test_the_test_input_reproduces_every_expected_tensor(bundle):
    x = np.load(bundle / "expected.npz")["input"]
    r = R.run(bundle, x)
    assert R.check(bundle, x, r, True).startswith("expected.npz")
    assert all(row["exact"] for row in r["rows"]) and r["totals"]["bytes"] > 0


def test_a_new_input_matches_the_independent_replay(bundle):
    test_x = np.load(bundle / "expected.npz")["input"]
    x = np.random.default_rng(3).integers(test_x.min(), test_x.max() + 1, size=test_x.shape)
    r = R.run(bundle, x)
    assert "replay" in R.check(bundle, x, r, False)
    assert all(row["exact"] for row in r["rows"])
    y_test = R.run(bundle, test_x)["tensors"][r["output"]]
    assert not np.array_equal(r["tensors"][r["output"]], y_test)                 # a different input, a different answer


def test_a_wrong_engine_is_caught(bundle, monkeypatch):
    real = R.PythonEngine.run
    monkeypatch.setattr(R.PythonEngine, "run", lambda self, tag, ops: [v + (tag == "edge") for v in real(self, tag, ops)])
    x = np.load(bundle / "expected.npz")["input"]
    r = R.run(bundle, x)
    R.check(bundle, x, r, True)
    assert not all(row["exact"] for row in r["rows"])


def test_the_weight_sums_are_measured_on_the_engine(bundle, monkeypatch):
    seen = []
    real = R.PythonEngine.run
    monkeypatch.setattr(R.PythonEngine, "run", lambda self, tag, ops: (seen.append(tag), real(self, tag, ops))[1])
    R.run(bundle, np.load(bundle / "expected.npz")["input"])
    assert seen == ["edge", "edge__weight_sums"]


def test_without_a_package_it_says_what_to_run(tmp_path, bundle):
    import shutil
    shutil.copy(bundle / "host_program.json", tmp_path / "host_program.json")
    with pytest.raises(FileNotFoundError, match="x2c package"):
        R.run(tmp_path, np.zeros((1, 28, 28)))


def test_main_rejects_an_input_of_the_wrong_shape(bundle, tmp_path):
    np.save(tmp_path / "x.npy", np.zeros((3, 3)))
    with pytest.raises(SystemExit, match="shape"):
        R.main([str(bundle), "--input", str(tmp_path / "x.npy")])
    assert R.main([str(bundle), "--random", "1"]) == 0
    assert (bundle / "run" / "run_report.json").is_file() and (bundle / "run" / "output.npy").is_file()
