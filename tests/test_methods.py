"""Tests for unpitou_rage.run, on tiny synthetic BIDS datasets."""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

import ants
import bids
import numpy as np
import pytest

from unpitou_rage import run

SHAPE = (16, 16, 16)


def write_image(path: Path, data: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    ants.image_write(ants.from_numpy(data.astype("float32")), str(path))
    return path


def add_mp2rage(root: Path, sub="01", ses=None, inv2=True) -> Path:
    """Add a UNIT1 (+ json, + INV2) to a dataset. File contents are irrelevant to the layout tests."""
    anat = root / f"sub-{sub}"
    prefix = f"sub-{sub}"
    if ses:
        anat /= f"ses-{ses}"
        prefix += f"_ses-{ses}"
    anat /= "anat"
    unit1 = write_image(anat / f"{prefix}_UNIT1.nii.gz", np.ones((4, 4, 4)))
    (anat / f"{prefix}_UNIT1.json").write_text(json.dumps({"MagneticFieldStrength": 3}))
    if inv2:
        write_image(anat / f"{prefix}_inv-2_MP2RAGE.nii.gz", np.ones((4, 4, 4)))
    return unit1


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    root = tmp_path / "bids"
    root.mkdir()
    (root / "dataset_description.json").write_text(json.dumps({"Name": "test", "BIDSVersion": "1.8.0"}))
    return root


@pytest.fixture
def out_dir(tmp_path: Path) -> Path:
    return tmp_path / "derivatives"


@pytest.fixture
def conversions(monkeypatch):
    """Replace the image processing with a stub, recording (unit1, inv2, out_path) calls."""
    calls = []

    def fake(unit1, inv2, out_path):
        calls.append((Path(unit1), Path(inv2), out_path))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.touch()

    monkeypatch.setattr(run, "mp2rage_to_t1w", fake)
    return calls


def run_main(monkeypatch, bids_path, derivatives_path, *extra):
    argv = ["unpitou-rage", str(bids_path), str(derivatives_path), "participant", *extra]
    monkeypatch.setattr(sys, "argv", argv)
    run.main()


# ----- parse_args


def test_parse_args_defaults(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["unpitou-rage", "in", "out", "participant"])
    args = run.parse_args()
    assert (args.bids_path, args.derivatives_path, args.process) == ("in", "out", "participant")
    assert args.participant_label == bids.layout.Query.ANY
    assert args.session_label == [bids.layout.Query.NONE, bids.layout.Query.ANY]


def test_parse_args_labels(monkeypatch):
    argv = ["x", "in", "out", "participant", "--participant-label", "01", "02", "--session-label", "a", "b"]
    monkeypatch.setattr(sys, "argv", argv)
    args = run.parse_args()
    assert args.participant_label == ["01", "02"]
    assert args.session_label == ["a", "b"]


@pytest.mark.parametrize("argv", [[], ["in"], ["in", "out"]])
def test_parse_args_missing_positionals(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["x", *argv])
    with pytest.raises(SystemExit):
        run.parse_args()


def test_module_entrypoint(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["unpitou-rage", "--help"])
    monkeypatch.delitem(sys.modules, "unpitou_rage.run")
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("unpitou_rage.run", run_name="__main__")
    assert exc.value.code == 0


# ----- mp2rage_to_t1w


@pytest.mark.parametrize("offset", [-0.5, 0.0, 100.0])
def test_combination_math(tmp_path, monkeypatch, offset):
    """(UNIT1 - min) * normalized INV2, with N4 stubbed out so the result is exact."""
    monkeypatch.setattr(ants, "abp_n4", lambda image: image)
    rng = np.random.default_rng(0)
    unit1 = rng.random(SHAPE).astype("float32") + offset
    inv2 = rng.random(SHAPE).astype("float32") * 500 + 20
    out = tmp_path / "out.nii.gz"
    run.mp2rage_to_t1w(write_image(tmp_path / "u.nii.gz", unit1), write_image(tmp_path / "i.nii.gz", inv2), out)
    expected = (unit1 - unit1.min()) * (inv2 - inv2.min()) / (inv2.max() - inv2.min())
    np.testing.assert_allclose(ants.image_read(str(out)).numpy(), expected, rtol=1e-4, atol=1e-5)


def test_n4_output_is_what_gets_normalized(tmp_path, monkeypatch):
    corrected = np.linspace(0, 1, np.prod(SHAPE)).reshape(SHAPE).astype("float32")
    monkeypatch.setattr(ants, "abp_n4", lambda image: image.new_image_like(corrected))
    unit1 = np.ones(SHAPE)
    unit1[0, 0, 0] = 0
    out = tmp_path / "out.nii.gz"
    run.mp2rage_to_t1w(
        write_image(tmp_path / "u.nii.gz", unit1), write_image(tmp_path / "i.nii.gz", np.ones(SHAPE)), out
    )
    np.testing.assert_allclose(ants.image_read(str(out)).numpy(), unit1 * corrected, atol=1e-6)


def test_real_n4_creates_parents_and_preserves_geometry(tmp_path):
    rng = np.random.default_rng(0)
    paths = []
    for name in ("u.nii.gz", "i.nii.gz"):
        image = ants.from_numpy(
            (rng.random((32, 32, 32)) * 100 + 10).astype("float32"), origin=(1, 2, 3), spacing=(0.8, 0.9, 1.1)
        )
        paths.append(tmp_path / name)
        ants.image_write(image, str(paths[-1]))
    out = tmp_path / "new" / "nested" / "out.nii.gz"
    run.mp2rage_to_t1w(*paths, out)
    result, source = ants.image_read(str(out)), ants.image_read(str(paths[0]))
    assert ants.image_physical_space_consistency(result, source)
    assert np.isfinite(result.numpy()).all()
    assert result.min() >= 0


# ----- main: discovery and pairing


def test_pairs_unit1_with_inv2(dataset, out_dir, monkeypatch, conversions):
    unit1 = add_mp2rage(dataset)
    write_image(unit1.parent / "sub-01_inv-1_MP2RAGE.nii.gz", np.ones((4, 4, 4)))
    run_main(monkeypatch, dataset, out_dir)
    [(got_unit1, got_inv2, _)] = conversions
    assert got_unit1 == unit1
    assert got_inv2 == unit1.parent / "sub-01_inv-2_MP2RAGE.nii.gz"


def test_missing_inv2(dataset, out_dir, monkeypatch, conversions):
    add_mp2rage(dataset, inv2=False)
    with pytest.raises(AssertionError, match="No second inversion"):
        run_main(monkeypatch, dataset, out_dir)
    assert not conversions


def test_multiple_inv2(dataset, out_dir, monkeypatch, conversions):
    unit1 = add_mp2rage(dataset)
    for r in (1, 2):
        write_image(unit1.parent / f"sub-01_run-{r}_inv-2_MP2RAGE.nii.gz", np.ones((4, 4, 4)))
    with pytest.raises(AssertionError, match="Multiple second inversion"):
        run_main(monkeypatch, dataset, out_dir)
    assert not conversions


def test_no_unit1_is_a_noop(dataset, out_dir, monkeypatch, conversions):
    run_main(monkeypatch, dataset, out_dir)
    assert not conversions
    assert not out_dir.exists()


@pytest.mark.parametrize(
    "extra, expected",
    [
        ([], {("01", "a"), ("01", "b"), ("02", "a"), ("03", None)}),
        (["--participant-label", "01"], {("01", "a"), ("01", "b")}),
        (["--participant-label", "02", "03"], {("02", "a"), ("03", None)}),
        (["--session-label", "a"], {("01", "a"), ("02", "a")}),
        (["--participant-label", "01", "--session-label", "b"], {("01", "b")}),
        (["--participant-label", "99"], set()),
    ],
)
def test_filters(dataset, out_dir, monkeypatch, conversions, extra, expected):
    files = {key: add_mp2rage(dataset, *key) for key in [("01", "a"), ("01", "b"), ("02", "a"), ("03", None)]}
    run_main(monkeypatch, dataset, out_dir, *extra)
    assert {c[0] for c in conversions} == {files[key] for key in expected}


@pytest.mark.parametrize(
    "extra",
    [
        pytest.param(["--participant-label", "sub-01"], id="sub-prefix"),
        pytest.param(["--session-label", "ses-a"], id="ses-prefix"),
    ],
)
def test_label_prefixes(dataset, out_dir, monkeypatch, conversions, extra):
    add_mp2rage(dataset, "01", "a")
    run_main(monkeypatch, dataset, out_dir, *extra)
    assert len(conversions) == 1


# ----- main: outputs


@pytest.mark.parametrize("ses", [None, "a"])
def test_output_location_and_sidecar(dataset, out_dir, monkeypatch, conversions, ses):
    unit1 = add_mp2rage(dataset, ses=ses)
    run_main(monkeypatch, dataset, out_dir)
    [(_, _, out_path)] = conversions
    assert out_path.parent == out_dir / unit1.parent.relative_to(dataset)
    assert out_path.name.endswith("_T1w.nii.gz")
    sidecar = out_path.parent / out_path.name.replace(".nii.gz", ".json")
    assert json.loads(sidecar.read_text()) == {"MagneticFieldStrength": 3}


def test_output_filename(dataset, out_dir, monkeypatch, conversions):
    add_mp2rage(dataset)
    run_main(monkeypatch, dataset, out_dir)
    assert conversions[0][2].name == "sub-01_acq-mp2rage_rec-unit1xinv2_T1w.nii.gz"


@pytest.mark.parametrize("entity", ["acq", "rec"])
def test_existing_labels_do_not_collide(dataset, out_dir, monkeypatch, conversions, entity):
    anat = dataset / "sub-01" / "anat"
    for label in ("highres", "lowres"):
        write_image(anat / f"sub-01_{entity}-{label}_UNIT1.nii.gz", np.ones((4, 4, 4)))
        (anat / f"sub-01_{entity}-{label}_UNIT1.json").write_text("{}")
        write_image(anat / f"sub-01_{entity}-{label}_inv-2_MP2RAGE.nii.gz", np.ones((4, 4, 4)))
    run_main(monkeypatch, dataset, out_dir)
    expected = {
        "acq": {f"sub-01_acq-{x}mp2rage_rec-unit1xinv2_T1w.nii.gz" for x in ("highres", "lowres")},
        "rec": {f"sub-01_acq-mp2rage_rec-{x}unit1xinv2_T1w.nii.gz" for x in ("highres", "lowres")},
    }
    assert {c[2].name for c in conversions} == expected[entity]


@pytest.mark.parametrize(
    "bids_arg, out_arg",
    [
        pytest.param("bids", "derivatives", id="bare-relative"),
        pytest.param(
            "./bids",
            "./derivatives",
            id="dot-relative",
        ),
        pytest.param(
            "bids/",
            "derivatives",
            id="trailing-slash",
        ),
    ],
)
def test_path_spellings(dataset, out_dir, monkeypatch, conversions, bids_arg, out_arg):
    add_mp2rage(dataset)
    before = set(dataset.rglob("*"))
    monkeypatch.chdir(dataset.parent)
    run_main(monkeypatch, bids_arg, out_arg)
    assert set(dataset.rglob("*")) == before, "input dataset was modified"
    assert conversions[0][2].resolve().parent == out_dir / "sub-01" / "anat"


# ----- end to end, nothing stubbed


def test_end_to_end(dataset, out_dir, monkeypatch):
    unit1 = add_mp2rage(dataset)
    rng = np.random.default_rng(0)
    for path in unit1.parent.glob("*.nii.gz"):
        write_image(path, rng.random((32, 32, 32)) * 100 + 10)
    run_main(monkeypatch, dataset, out_dir)
    assert len(list(out_dir.rglob("*_T1w.nii.gz"))) == 1
    assert len(list(out_dir.rglob("*_T1w.json"))) == 1
