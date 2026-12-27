"""CPU checks for the report grid, CLI defaults and branching behavior."""

import json

import numpy as np
import pytest
import torch

import model as branch
from coupling import StaticSettings
from model import advance
from predict import parse_args
from train import verify
from utils import MULTIPLIERS, ROOT, STEPS, Endpoints, prediction_dir, read_options, run_root


@pytest.fixture(scope="module", autouse=True)
def double_precision():
    dtype, threads = torch.get_default_dtype(), torch.get_num_threads()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    yield
    torch.set_default_dtype(dtype)
    torch.set_num_threads(threads)


@pytest.fixture(scope="module")
def data():
    return Endpoints(ROOT / "data", 17, mmd=4)


def test_model_grid():
    assert {v.name for v in branch.VARIANTS} == {"source_exp_z", "source_exp_no_z"}
    args = parse_args([])
    mmd, use_z = read_options(ROOT / "config.json")
    assert (args.mmd, args.variants) == (mmd, [branch.Variant(use_z)])
    assert parse_args(["--all"]).variants == list(branch.VARIANTS)
    assert parse_args(["--no-z"]).variants == [branch.Variant(False)]
    for invalid in (
        ["--all", "--no-z"],
        ["--growth", "rate"],
        ["--law", "usb"],
        ["--beta", "1"],
        ["--mmd", "0"],
    ):
        with pytest.raises(SystemExit):
            parse_args(invalid)


def test_config_and_fixed_prior(tmp_path):
    options = tmp_path / "config.json"
    for mmd in MULTIPLIERS:
        options.write_text(json.dumps(dict(mmd_multiplier=mmd, use_z=False)))
        assert read_options(options) == (mmd, False)
    for key in ("beta_static", "beta_path", "growth", "law"):
        options.write_text(json.dumps(dict(mmd_multiplier=4, use_z=False, **{key: 1})))
        with pytest.raises(ValueError):
            read_options(options)
    with pytest.raises(TypeError):
        StaticSettings(beta_static=0.8)
    with pytest.raises(ValueError):
        Endpoints(ROOT / "data", 17, mmd=8)


@pytest.mark.parametrize("mmd", MULTIPLIERS)
def test_mmd_assets_and_weights(mmd):
    args = parse_args(["--mmd", str(mmd), "--no-z"])
    root = run_root(mmd)
    assert args.variants == [branch.Variant(False)]
    assert args.data == root / "data" and args.checkpoints == root / "checkpoints"
    assert args.out == prediction_dir(mmd)
    d = Endpoints(ROOT / "data", 17, 4)
    if mmd == 4:
        verify(d, args.checkpoints / "seed17")
    weights = StaticSettings(mmd).weights(d.a, d.b)
    np.testing.assert_allclose(weights, StaticSettings(4).weights(d.a, d.b) * (mmd / 4))
    assert StaticSettings(mmd).beta_static == 1


def test_binary_probabilities_and_bounds():
    # Midpoints give exact frequencies at the selected dyadic probabilities.
    u = (torch.arange(1024)[:, None] + 0.5) / 1024
    raw = torch.tensor([-0.1, 0.0, 0.25, 1.0, 1.125, 2.0, 2.00001, 4.0])
    n = branch.draw_children(raw, u)
    assert torch.all((n >= 0) & (n <= 2))
    assert torch.all(n[:, raw <= 1] <= 1) and torch.all(n[:, raw >= 1] >= 1)
    torch.testing.assert_close(n.double().mean(0), raw.clamp(0, 2), rtol=0, atol=0)


def test_expected_mass_and_extinction(data):
    g = torch.tensor(data.g)
    positive = g > 0
    zero = int(torch.where(~positive)[0][0])
    ratios = branch.step_ratios(g)
    survival = 1 - torch.arange(1, STEPS + 1) / STEPS
    assert ratios.min() >= 0 and ratios.max() < 2
    torch.testing.assert_close(ratios[:, zero].cumprod(0), survival)
    assert (ratios[-1, ~positive] == 0).all()
    for k in (STEPS // 2, STEPS):
        torch.testing.assert_close(ratios[:k, positive].prod(0), g[positive].pow(k / STEPS))
    shared = torch.tensor(data.shared)
    exact = ratios[:, shared].prod(0).sum()
    assert exact.item() == pytest.approx(np.isin(data.b, data.ids).sum())


@pytest.mark.parametrize("variant", branch.VARIANTS, ids=lambda v: v.name)
def test_free_source_families(variant, monkeypatch):
    mmd = 4
    data = Endpoints(run_root(mmd) / "data", 17, mmd)
    # Keep real free origins, with enough positive and zero rows to see both at D4.
    free = np.flatnonzero(~data.shared)
    selected = np.r_[free[data.g[free] > 1][:16], free[data.g[free] == 0][:64]]
    assert len(selected) == 80
    monkeypatch.setattr(data, "shared", ~np.isin(np.arange(len(data.g)), selected))
    if not variant.use_z:
        monkeypatch.setattr(data, "probabilities", lambda *_: pytest.fail("Queried z in no-z mode"))
    folder = run_root(mmd) / "checkpoints" / "seed17"
    sim = branch.Branching(data, folder, "cpu", "free", variant)
    assert sim.npos == 16 and set(sim.rows) == set(selected)
    roots = torch.arange(len(selected))
    marks = sim.rng(340000)
    before = marks.get_state()
    z = sim.sample(roots, marks)
    if variant.use_z:
        assert (z[:16] < len(data.centers)).all() and (z[16:] == len(data.centers)).all()
    else:
        assert sim.codes is None and (z == -1).all() and torch.equal(before, marks.get_state())

    step = STEPS // 4
    expected = torch.tensor(data.g[sim.rows[:16]]).pow(1 / STEPS)
    actual = sim.ratios[step]
    torch.testing.assert_close(actual[:16], expected)
    assert (actual[16:] == (STEPS - step - 1) / (STEPS - step)).all()

    skip_flags = []

    def checked_advance(*args, **kwargs):
        skip_flags.append(kwargs["omit_extinct"])
        return advance(*args, **kwargs)

    monkeypatch.setattr(branch, "advance", checked_advance)
    snap, audit = sim.batch(0, reps=1)
    assert skip_flags == [False] * (STEPS // 2) + [True] * (STEPS // 2)
    assert np.any(data.g[snap["row_mid"]] == 0)
    assert np.all(data.g[snap["row_end"]] > 0)
    assert len(snap["row_end"]) == len(selected) + audit["birth"] - audit["loss"]
    if not variant.use_z:
        assert audit["switches"] == 0
    if variant.use_z:
        skip_flags.clear()
        recorded, full = sim.batch(0, reps=1, record=lambda *_: None)
        assert not any(skip_flags) and full == audit
        for name in snap:
            np.testing.assert_array_equal(recorded[name], snap[name])
        # Fixed G makes the family sizes independent of the velocity condition.
        other = branch.Variant(False)
        plain = branch.Branching(data, folder, "cpu", "free", other)
        no_z, _ = plain.batch(0, reps=1)
        for tag in ("mid", "end"):
            np.testing.assert_array_equal(no_z["row_" + tag], snap["row_" + tag])


def test_omit_extinct_preserves_survivors_and_noise_stream():
    # A mixed block followed by a complete zero-only tail tests the real block boundary.
    x = torch.zeros(65536 + 9, 2)
    npos = 65536 - 3
    calls = []

    def drift(points, time, code, nzero):
        calls.append((len(points), nzero))
        return points + time

    def run(skip):
        gen = torch.Generator().manual_seed(17)
        result = advance(drift, x, STEPS // 2, len(x) - npos, gen, omit_extinct=skip)
        return result, gen.get_state()

    full, state = run(False)
    assert calls == [(65536, 3)] * 2 + [(9, 9)] * 2
    calls.clear()
    fast, after = run(True)
    assert calls == [(65536, 3)] * 2
    assert torch.equal(full[:npos], fast[:npos]) and torch.equal(state, after)


def test_training_stages_and_initialization(data):
    """Take one real CPU step for each training phase and condition."""
    from train import Batches, Learner

    bat = Batches(data, "cpu")
    primary_sample = bat.get("latent")[0]
    residual_sample = bat.get("zero")[0]
    for arm, n in [("strong", 289330), ("latent", 302130)]:
        learner = Learner(data.seed, arm, None, "cpu", torch.tensor(1e-3))
        assert sum(p.numel() for p in learner.net.parameters()) == n
        if arm == "latent":
            assert torch.count_nonzero(learner.net[0].weight[:, 51:]) == 0
        assert torch.isfinite(learner.step(primary_sample))
        residual = Learner(data.seed, arm, learner.net, "cpu", torch.tensor(1e-3))
        assert sum(p.numel() for p in residual.net.parameters()) == 14898
        assert not any(p.requires_grad for p in learner.net.parameters())
        assert torch.isfinite(residual.step(residual_sample))


@pytest.mark.parametrize("seed", [17, 18, 19])
def test_release_scores_and_weights(seed):
    """Check the input, weights, readouts and fate proportions of both 5×256 runs."""
    from benchmark import validate_one

    d = Endpoints(ROOT / "data", seed, mmd=4)
    weights = ROOT / "checkpoints" / f"seed{seed}"
    verify(d, weights)
    for variant in branch.VARIANTS:
        folder = prediction_dir(4) / variant.name / f"seed{seed}"
        _, _, _, audit = validate_one(d, variant, folder, weights)
        assert audit["above_two"] == audit["below_zero"] == 0


def test_snapshot_request_requires_fresh_directory():
    from predict import run

    args = parse_args(["--device", "cpu", "--z", "--save-snapshots"])
    with pytest.raises(ValueError, match="fresh --out"):
        run(args, 17, branch.Variant(True))


@pytest.mark.parametrize(
    "use_z,arm,filename", [(True, "latent", "latent.pt"), (False, "strong", "E.pt")]
)
def test_forward_matches_saved_networks(data, use_z, arm, filename):
    """Reconstruct the original forward pass directly from the published parameters."""
    path = ROOT / "checkpoints" / "seed17" / filename
    model = branch.FateCOT4.from_checkpoint(path, 17, "cpu", arm)
    state = torch.load(path, map_location="cpu", weights_only=True)
    x = torch.from_numpy(data.x[:4])
    code = torch.from_numpy(data.centers[:4]) if use_z else None
    xt = torch.cat([x, x.new_full((4, 1), 0.5)], dim=1)

    def mlp(features, weights):
        for i in range(0, len(weights), 2):
            features = torch.nn.functional.linear(
                features, weights[f"{i}.weight"], weights[f"{i}.bias"]
            )
            if i + 2 < len(weights):
                features = torch.nn.functional.silu(features)
        return features

    expected = mlp(torch.cat([xt, code], dim=1) if use_z else xt, state["base"])
    expected[-1:] += mlp(xt[-1:], state["residual"])
    torch.testing.assert_close(model(x, 0.5, code, nzero=1), expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="destination code"):
        model(x, 0.5, None if use_z else x)
