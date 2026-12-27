"""Prepare, fit or verify static endpoint couplings for FateCOT4."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy import sparse
from scipy.io import mmread
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from utils import ROOT, SEEDS, add_mmd, run_root

from . import (
    StaticSettings,
    bandwidths,
    build,
    check_inputs,
    fit_centers,
    load_static,
    read_endpoints,
)
from .utils_mmd import gaussian_kernel


def expression_coordinates(counts, training_rows):
    """Use D2/D6 to fit the HVGs and centered PCA, then project all three days."""
    import anndata as ad
    import scanpy as sc

    counts = counts.astype(np.float64)
    totals = np.asarray(counts.sum(axis=1)).ravel()
    if not np.isfinite(counts.data).all() or (counts.data < 0).any() or (totals <= 0).any():
        raise ValueError("Expression must be finite, nonnegative, and nonempty per cell")
    logged = counts.multiply((10_000 / totals)[:, None]).tocsr()
    logged.data = np.log1p(logged.data)
    train = logged[training_rows]
    candidates = np.flatnonzero(train.getnnz(axis=0) >= 20)
    hvg = sc.pp.highly_variable_genes(
        ad.AnnData(train[:, candidates]),
        flavor="seurat",
        n_top_genes=2000,
        n_bins=20,
        inplace=False,
    )
    genes = candidates[hvg["highly_variable"].to_numpy()]
    expression = logged[:, genes].toarray()
    pca = PCA(n_components=50, svd_solver="randomized", random_state=2027)
    pca.fit(expression[training_rows])
    return pca.transform(expression)


def prepare(data_dir, output):
    """Read the author's cell-by-gene and cell-by-clone Matrix Market files."""

    import pandas as pd

    def source(suffix):
        return data_dir / ("stateFate_inVitro_" + suffix)

    if output.suffix != ".npz":
        raise ValueError("Choose a .npz output path")
    if output.exists():
        raise FileExistsError(output)
    metadata = pd.read_csv(source("metadata.txt.gz"), sep="\t")
    selected = (
        metadata["Starting population"].eq("Lin-Kit+Sca1+")
        & metadata["Well"].isin([0, 1])
        & metadata["Time point"].isin([2, 4, 6])
    )
    rows = np.flatnonzero(selected)
    cells = metadata.iloc[rows]
    days = cells["Time point"].to_numpy(dtype=int)
    if set(days) != {2, 4, 6}:
        raise ValueError("Expected D2, D4 and D6 cells from LSK / wells 0 and 1")
    clones = mmread(source("clone_matrix.mtx.gz")).tocsr()[rows]
    if (clones.getnnz(axis=1) > 1).any():
        raise ValueError("A cell belongs to multiple clones")
    barcode = np.full(len(rows), -1, dtype=int)
    labeled, clone_ids = clones.nonzero()
    barcode[labeled] = clone_ids
    counts = mmread(source("normed_counts.mtx.gz")).tocsr()[rows]
    points = expression_coordinates(counts, np.isin(days, [2, 6]))
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        points=points,
        day=days,
        barcode=barcode,
        original_rows=rows,
        cell_types=cells["Cell type annotation"].to_numpy(dtype=str),
    )


def objective(folder, endpoints, settings=StaticSettings()):
    """Recompute geometry and MMD with only the within-clone kernel blocks needed by P."""
    x, y, left, right, _ = endpoints
    plan = sparse.load_npz(folder / "coupling.npz").tocsr()
    frame, _ = load_static(folder)
    sx = frame.S(torch.from_numpy(x)).detach().numpy()
    edges = plan.tocoo()
    offset = ((sx - x) ** 2).sum(1) * (1 - float(frame.alpha)) / float(frame.alpha)
    d = ((sx[edges.row] - y[edges.col]) ** 2).sum(1) + offset[edges.row]
    geometry = edges.data @ d / len(y)
    ids = np.intersect1d(left[left >= 0], right)
    lam = settings.weights(left, right)
    scales = bandwidths(y)
    mmd = 0.0
    for k, c in enumerate(ids):
        target = right == c
        error = (plan[left == c].sum(0).A1 - target) / target.sum()
        use = np.flatnonzero(error)
        if len(use):
            e = error[use]
            mmd += lam[k] * (e @ gaussian_kernel(y[use], scales) @ e)
    mmd /= len(ids)
    return lam.mean(), geometry, mmd, geometry + mmd


def verify(data):
    with Path(__file__).with_name("released.csv").open() as handle:
        expected = list(csv.DictReader(handle))
    assert tuple(int(row["seed"]) for row in expected) == SEEDS
    settings = StaticSettings(4)
    check_inputs(data, SEEDS, settings)
    _, endpoints = read_endpoints(data)
    centers, ids = fit_centers(endpoints[1])
    with np.load(data / "larry_centers.npz") as archive:
        np.testing.assert_array_equal(ids, archive["ids"])
        np.testing.assert_allclose(centers, archive["centers"], rtol=0, atol=1e-10)
    for row in expected:
        label = "seed" + row["seed"]
        folder = data / label
        joint = json.loads((folder / "static.json").read_text())
        fixed = json.loads((folder / "refine.json").read_text())
        assert len(joint["rounds"]) == 7
        for key, step in (("joint", joint["rounds"][-1][-1]), ("fixed", fixed["iterations"][-1])):
            assert int(row[key + "_iterations"]) == step["iteration"]
            np.testing.assert_allclose(
                float(row[key + "_gap"]), step["relative_gap"], atol=1e-12, rtol=0
            )
        actual = objective(folder, endpoints, settings)
        np.testing.assert_allclose(
            actual[1:],
            [fixed["transport"], fixed["mmd"], fixed["iterations"][-1]["objective"]],
            rtol=0,
            atol=1e-9,
        )
        ref = [float(row[key]) for key in ("mean_lambda", "geometry", "mmd", "objective")]
        np.testing.assert_allclose(actual, ref, rtol=0, atol=1e-9)
        print(
            f"{label} objective {actual[-1]:.10f}, geometry {actual[1]:.10f}, weighted MMD {actual[2]:.10f}"
        )


def smoke():
    """Exercise both native oracles, all training phases and a resume on a tiny dataset."""
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        rng = np.random.default_rng(301)
        x = rng.normal(size=(62, 4))
        y = rng.normal(size=(43, 4))
        np.savez(
            root / "processed.npz",
            points=np.vstack([x, y]),
            barcode=np.r_[
                [2, 3, 4, 4], np.full(len(x) - 4, -1), [2, 2, 3, 4, 4, 4], np.full(len(y) - 6, -1)
            ],
            day=np.r_[np.full(len(x), 2), np.full(len(y), 6)],
        )
        _, endpoints = read_endpoints(root)
        settings = StaticSettings(4)
        out = root / "fit"
        build(root, out, [17], settings)
        before = (out / "seed17/coupling.npz").read_bytes()
        build(root, out, [17], settings)
        assert before == (out / "seed17/coupling.npz").read_bytes()
        fitted = json.loads((out / "seed17/static.json").read_text())
        final = json.loads((out / "seed17/refine.json").read_text())
        assert fitted["static_beta"] == final["beta"] == settings.beta_static
        lam = settings.weights(*endpoints[2:4])
        assert fitted["mean_clone_lambda"] == final["mean_lambda"] == lam.mean()
        _, geom, mmd, _ = objective(out / "seed17", endpoints, settings)
        np.testing.assert_allclose(
            [geom, mmd], [final["transport"], final["mmd"]], atol=1e-9, rtol=0
        )
        with np.testing.assert_raises_regex(ValueError, "Static settings differ"):
            settings.check_resume({})
        with np.testing.assert_raises_regex(ValueError, "Static settings differ"):
            settings.check_resume({"settings": {**final["settings"], "mmd_multiplier": 1}})
        print("Small-data refit, resume and settings checks passed.")


def main():
    cli = argparse.ArgumentParser(prog="python -m coupling", description=__doc__)
    add_mmd(cli)
    cli.add_argument("--data", type=Path, help="Override the input data directory.")
    cli.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="New or resumable directory for a full static refit")
    mode.add_argument("--check-only", action="store_true", help="Check supplied static inputs")
    mode.add_argument(
        "--verify", action="store_true", help="Recompute the three published x4 objectives."
    )
    mode.add_argument(
        "--smoke", action="store_true", help="Verify x4 and run a small end-to-end refit on CPU."
    )
    mode.add_argument(
        "--prepare",
        type=Path,
        nargs=2,
        metavar=("RAW_DIR", "OUTPUT_NPZ"),
        help="Prepare LARRY expression coordinates from raw files.",
    )
    args = cli.parse_args()
    if args.prepare:
        with threadpool_limits(2):
            prepare(*args.prepare)
        return
    if (args.smoke or args.verify) and (args.mmd != 4 or tuple(args.seeds) != SEEDS):
        cli.error("Published objectives cover x4 with all seeds. Use --check-only for other runs.")
    settings = StaticSettings(args.mmd)
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    with threadpool_limits(1):
        if args.verify or args.smoke:
            verify(args.data or ROOT / "data")
            if args.smoke:
                smoke()
        elif args.check_only:
            check_inputs(args.data or run_root(args.mmd) / "data", args.seeds, settings)
        else:
            build(args.data or ROOT / "data", args.out, args.seeds, settings)


if __name__ == "__main__":
    main()
