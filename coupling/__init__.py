"""Fit or load endpoint couplings for FateCOT4. Run with python -m coupling."""

import json
import shutil
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from utils import DEFAULT_MMD, sha, validate_mmd, write_json

from .transport import compile_oracle, fit_joint, refine
from .utils_mmd import fit_coupling, gaussian_kernel
from .utils_ot import COTFrame, column_mass, load_static, normalize_snapshots, row_mass

__all__ = [
    "COTFrame",
    "StaticSettings",
    "build",
    "build_growth_prior",
    "check_inputs",
    "fit_coupling",
    "load_static",
    "read_endpoints",
]


@dataclass(frozen=True)
class StaticSettings:
    """Both stages must use the same multiplier from the selected run configuration."""

    mmd_multiplier: int = DEFAULT_MMD
    # Fixed metadata for checking saved solves, never constructor options.
    beta_static: float = field(default=1.0, init=False)
    joint_mmd: str = field(default="count", init=False)

    def __post_init__(self):
        validate_mmd(self.mmd_multiplier)

    def weights(self, left, right):
        """Compute once on all D2 rows, before dropping any zero-growth sources."""
        ids = np.intersect1d(left[left >= 0], right)
        a = np.array([(left == c).sum() for c in ids])
        b = np.array([(right == c).sum() for c in ids])
        relative = (b / len(right)) / (a / len(left))
        return self.mmd_multiplier * (b / b.mean() * relative.mean())

    def check_resume(self, record):
        saved = record.get("settings")
        if saved != asdict(self):
            raise ValueError(f"Static settings differ from {saved}. Choose a new --out directory.")


def simplex(v, mass):
    """Project a vector onto the nonnegative simplex with prescribed total mass."""
    ordered = np.sort(v)[::-1]
    level = (np.cumsum(ordered) - mass) / np.arange(1, len(v) + 1)
    return np.maximum(v - level[np.flatnonzero(ordered > level)[-1]], 0.0)


def build_growth_prior(x, left, right, k=15):
    """Extend clone count ratios to all D2 cells on a kNN graph at fixed total mass."""
    n, m = len(x), len(right)
    ids = np.intersect1d(left[left >= 0], right[right >= 0])
    known = np.isin(left, ids)
    h = np.full(n, m / n)
    for c in ids:
        h[left == c] = (right == c).sum() / (left == c).sum()
    if h[known].min() < 0:
        raise ValueError("Observed anchor below positivity floor")
    residual = m - h[known].sum()
    if residual <= 0 or known.all():
        raise ValueError("Free growth mass required for the LARRY joint experiment")
    search = NearestNeighbors(n_neighbors=k, algorithm="brute", n_jobs=1).fit(x)
    distances, ix = search.kneighbors()
    width = np.median(distances[:, -1])
    weights = np.exp(-0.5 * (distances / width) ** 2)
    w = sparse.csr_matrix((weights.ravel(), (np.repeat(np.arange(n), k), ix.ravel())), shape=(n, n))
    w = w.maximum(w.T)
    degree = np.asarray(w.sum(1)).ravel()
    # g' L g equals the normalized undirected weighted squared difference.
    lap = (sparse.diags(degree) - w) / (degree.sum() / 2)
    step = 1 / (1 + 2 * n * degree.max() / (degree.sum() / 2))
    for iteration in range(2500):
        previous = h.copy()
        grad = n * (lap @ h) + h - m / n
        h[~known] = simplex((h - step * grad)[~known], residual)
        if np.max(abs(h - previous)) < 1e-10:
            break
    else:
        raise RuntimeError("Growth prior did not converge")
    np.testing.assert_allclose(h.sum(), m, atol=1e-8, rtol=0)
    return lap.tocsr(), h, known, width


@contextmanager
def locked(folder):
    """Serialize native builds and resumed fits in a shared output directory."""
    import fcntl

    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


ZERO_TOL = 1e-12
ENDPOINT_DAYS = (2, 6)


def read_endpoints(folder):
    """Read only D2 and D6 expression coordinates and clone labels."""
    with np.load(folder / "processed.npz") as data:
        cells = data["points"]
        clones = data["barcode"]
        days = data["day"]
        points = [cells[days == d] for d in ENDPOINT_DAYS]
        left, right = [clones[days == d] for d in ENDPOINT_DAYS]
    if not all(len(p) and np.isfinite(p).all() for p in points):
        raise ValueError("Both D2 and D6 need finite expression coordinates")
    if not np.intersect1d(left[left >= 0], right).size:
        raise ValueError("No shared endpoint clones")
    (x, y), _, norm = normalize_snapshots(points, ENDPOINT_DAYS)
    return points, (x, y, left, right, norm)


def fit_centers(y):
    """Fixed 32-cluster D6 codebook shared across model seeds."""
    model = KMeans(n_clusters=32, init="k-means++", random_state=1701, n_init=10, tol=1e-5).fit(y)
    return model.cluster_centers_, model.labels_


def bandwidths(y):
    """Recover the same median scale in the static fit and the sparse audit."""
    sample = np.random.default_rng(2027).choice(len(y), min(len(y), 1024), replace=False)
    distances = pdist(y[sample])
    bandwidth = np.median(distances[distances > 0])
    return bandwidth * np.array([0.5, 1.0, 2.0])


def clean(plan):
    """Only clear rows below the growth tolerance. Retain tiny edges of positive rows."""
    growth = row_mass(plan)
    tiny = (growth > 0) & (growth < ZERO_TOL)
    info = dict(tiny_rows=int(tiny.sum()), removed_mass=float(growth[tiny].sum()))
    growth[tiny] = 0
    plan = (sparse.diags((growth > 0).astype(float)) @ plan).tocsr()
    plan.eliminate_zeros()
    plan.sort_indices()
    return plan, growth, info


def validate(folder, endpoints, settings=StaticSettings()):
    """Check frame normalization, two different marginal conventions and clone budgets."""
    x, y, left, right, norm = endpoints
    lam = settings.weights(left, right)
    for label, weight_key in (("static", "mean_clone_lambda"), ("refine", "mean_lambda")):
        record = json.loads((folder / f"{label}.json").read_text())
        settings.check_resume(record)
        if folder.name != f"seed{record['seed']}":
            raise ValueError(f"Wrong seed in {folder}/{label}.json")
        if label == "static":
            if record["static_beta"] != settings.beta_static:
                raise ValueError(f"Wrong growth prior in {folder}/static.json")
        elif (
            record["beta"] != settings.beta_static
            or record["multiplier"] != settings.mmd_multiplier
        ):
            raise ValueError(f"Wrong growth prior or coefficient in {folder}/refine.json")
        np.testing.assert_allclose(record[weight_key], lam.mean(), atol=1e-12, rtol=0)
    frame, saved = load_static(folder)
    frame.audit()
    for key in ("center", "scale"):
        np.testing.assert_allclose(saved[key], norm[key], rtol=0, atol=1e-12)
    with np.load(folder / "growth.npz") as z:
        g = z["growth"]
    if np.any(g < 0) or np.any((g > 0) & (g < ZERO_TOL)) or not np.isfinite(g).all():
        raise ValueError("Invalid source growth")
    for file, rows, cols in (
        ("joint.npz", g, 1.0),
        ("coupling.npz", g, 1.0),
        ("balanced.npz", 1 / len(x), 1 / len(y)),
    ):
        p = sparse.load_npz(folder / file).tocsr()
        if p.shape != (len(x), len(y)) or not np.isfinite(p.data).all() or (p.data <= 0).any():
            raise ValueError(f"Invalid transport plan {folder/file}")
        np.testing.assert_allclose(row_mass(p), rows, rtol=1e-11, atol=1e-13)
        np.testing.assert_allclose(column_mass(p), cols, rtol=0, atol=1e-8)
    ids = np.intersect1d(left[left >= 0], right)
    np.testing.assert_allclose(
        [g[left == c].sum() for c in ids], [(right == c).sum() for c in ids], rtol=0, atol=1e-8
    )
    print(
        f"Verified {folder.name} with {len(ids)} shared clones, {(g==0).sum()} zero rows",
        flush=True,
    )


def check_inputs(folder, seeds, settings=StaticSettings()):
    """Validate stored D6 centers, frame, growth and transport plans for every seed."""
    folder = Path(folder)
    _, endpoints = read_endpoints(folder)
    y = endpoints[1]
    with np.load(folder / "larry_centers.npz") as data:
        c, ids = data["centers"], data["ids"]
    np.testing.assert_array_equal(np.unique(ids), np.arange(32))
    np.testing.assert_allclose(
        c, np.stack([y[ids == k].mean(0) for k in range(32)]), rtol=0, atol=1e-9
    )
    for seed in seeds:
        validate(folder / f"seed{seed}", endpoints, settings)


def fit_seed(seed, endpoints, prior, kernel, library, out, settings):
    """Fit S,G,P jointly, remove numerical zeros, then reassign destinations."""
    work = out / ".work" / f"seed{seed}"
    work.mkdir(exist_ok=True)
    dest = out / f"seed{seed}"
    dest.mkdir(exist_ok=True)
    lap, h, known, _ = prior
    weights = settings.weights(*endpoints[2:4])
    checkpoint = work / "static.json"
    if checkpoint.exists():
        settings.check_resume(json.loads(checkpoint.read_text()))
    else:
        fit_joint(seed, endpoints, h, known, lap, kernel, library, work, settings, weights)
    frame, _ = load_static(work)
    plan, g, info = clean(sparse.load_npz(work / "coupling.npz").tocsr())
    refined, diag = refine(plan, frame, endpoints, kernel, library, weights)
    shutil.copyfile(checkpoint, dest / "static.json")
    sparse.save_npz(dest / "joint.npz", plan)
    sparse.save_npz(dest / "coupling.npz", refined)
    np.savez_compressed(dest / "growth.npz", growth=g)
    shutil.copyfile(work / "frame.pt", dest / "frame.pt")
    write_json(
        dest / "refine.json",
        dict(
            seed=seed,
            settings=asdict(settings),
            beta=settings.beta_static,
            multiplier=settings.mmd_multiplier,
            **info,
            **diag,
        ),
    )


def fit_balanced(seed, points, labels, library, dest):
    """Zero-growth rows use only conditional probabilities from this balanced plan."""
    with threadpool_limits(2):
        plan, _, _, info = fit_coupling(points, labels, seed=seed, library=library)
    sparse.save_npz(dest / "balanced.npz", plan)
    write_json(dest / "balanced.json", info)


def build(data, out, seeds, settings=StaticSettings()):
    """Sequential full-size fitting. A fresh output directory protects the bundled run."""
    data, out = Path(data).resolve(), Path(out).resolve()
    if data == out:
        raise ValueError("Choose an output directory separate from the input data")
    points, endpoints = read_endpoints(data)
    x, y, left, right, _ = endpoints
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    work = out / ".work"
    with locked(work), threadpool_limits(1):
        digest = sha(data / "processed.npz")
        manifest = work / "input.json"
        if manifest.exists():
            saved = json.loads(manifest.read_text())
            settings.check_resume(saved)
            if saved["sha256"] != digest:
                raise ValueError("This directory contains a fit for different data")
        elif any(p != work for p in out.iterdir()) or any(
            p.name != ".lock" for p in work.iterdir()
        ):
            raise FileExistsError("Start with an empty --out folder")
        else:
            write_json(manifest, dict(sha256=digest, settings=asdict(settings)))
        for name in ("processed.npz", "directions.npz"):
            if (data / name).is_file():
                shutil.copyfile(data / name, out / name)
        if not (out / "larry_centers.npz").exists():
            centers, ids = fit_centers(y)
            np.savez(out / "larry_centers.npz", centers=centers, ids=ids)
        pending = []
        for seed in seeds:
            result = out / f"seed{seed}/refine.json"
            if result.exists():
                settings.check_resume(json.loads(result.read_text()))
            else:
                pending.append(seed)
        if pending:
            library = compile_oracle(work)
            prior = build_growth_prior(x, left, right)
            kernel = gaussian_kernel(y, bandwidths(y))
            for seed in pending:
                fit_seed(seed, endpoints, prior, kernel, library, out, settings)
            del kernel
        for seed in seeds:
            dest = out / f"seed{seed}"
            if not (dest / "balanced.json").exists():
                fit_balanced(seed, points, [left, right], compile_oracle(work, "priced"), dest)
        check_inputs(out, seeds, settings)
