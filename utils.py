"""Shared experiment settings, input data and on-demand access to published records."""

import hashlib
import json
import tempfile
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import psutil
import torch
from scipy import sparse

ROOT = Path(__file__).resolve().parent
MULTIPLIERS = (4, 8, 16)
SEEDS = (17, 18, 19)
# Shared training and simulation protocol for the published 5×256 experiment.
BATCH = 256
EPOCH_STEPS = 12_000  # Optimizer updates per training stage
K = 32  # D6 destination clusters
STEPS = 200  # Heun steps over [0, 1]
N = 128  # Independent simulated trees per origin
A = 0.15  # Peak bridge noise, sigma(t) = 4 A t (1 - t)


def validate_mmd(value):
    if type(value) is not int or value not in MULTIPLIERS:
        raise ValueError(f"mmd_multiplier must be one of {MULTIPLIERS}")
    return value


def read_options(path):
    options = json.loads(path.read_text())
    if not isinstance(options, dict) or set(options) != {"mmd_multiplier", "use_z"}:
        raise ValueError("Expected exactly mmd_multiplier and use_z in config.json")
    if type(options["use_z"]) is not bool:
        raise ValueError("use_z must be true or false")
    return validate_mmd(options["mmd_multiplier"]), options["use_z"]


DEFAULT_MMD, DEFAULT_Z = read_options(ROOT / "config.json")


def add_mmd(parser):
    parser.add_argument(
        "--mmd",
        type=int,
        choices=MULTIPLIERS,
        default=DEFAULT_MMD,
        help="D6-count MMD multiplier in both coupling stages (default %(default)s).",
    )


def run_root(mmd):
    """The published x4 run is at the top level. Other weights have separate assets."""
    return ROOT if validate_mmd(mmd) == 4 else ROOT / "outputs" / f"x{mmd}"


def protocol(mmd):
    """Fixed experiment metadata in the original order for reproducible cache checks.

    The two velocities are trained together. The prediction signature additionally
    identifies the chosen condition via its method name and checkpoint digest.
    """
    return dict(
        velocity="5x256",
        dataset="larry",
        kind="binary",
        plan=f"count{mmd}",
        mmd_multiplier=validate_mmd(mmd),
        condition=["z", "none"],
        mass="log",
        extinction="linear",
        branch="binary",
        beta_static=1,
        beta_path=0,
        seeds=list(SEEDS),
        steps_per_phase=EPOCH_STEPS,
        batch=BATCH,
        trees_per_source=N,
        heun_steps=STEPS,
        noise=A,
        clusters=K,
        joint_mmd="count",
    )


def protocol_digest(mmd):
    content = json.dumps(protocol(mmd), indent=2) + "\n"
    return hashlib.sha256(content.encode()).hexdigest()


# Only the fixed publication records and external controls use compressed assets.
@lru_cache(maxsize=2)
def asset_dir(name):
    """Expand local data bundles once, outside the source tree tracked by Git."""
    if name not in {"results", "baselines"}:
        raise ValueError(f"Unknown asset group: {name}")
    archives = sorted((ROOT / "assets").glob(name + "*.zip"))
    if not archives:
        raise FileNotFoundError(f"Missing {name} data under {ROOT / 'assets'}")
    digest = hashlib.sha256("".join(sha(a) for a in archives).encode()).hexdigest()[:16]
    target = ROOT / "build" / "cache" / f"{name}-{digest}"
    if target.is_dir():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / name
        for archive in archives:
            with ZipFile(archive) as source:
                source.extractall(staged)
        try:
            staged.rename(target)
        except OSError:
            if not target.is_dir():  # Other processes may have finished first.
                raise
    return target


def prediction_dir(mmd):
    """Use the three archived ×4 runs, or a separate working directory for a new fit."""
    return asset_dir("results") if mmd == 4 else run_root(mmd) / "results"


def setup(device):
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    if psutil.virtual_memory().available < 6 * 2**30:
        raise MemoryError("Less than 6 GiB of host memory available.")
    if device == "cuda":
        free, total = torch.cuda.mem_get_info()
        if free < 6 * 2**30:
            raise MemoryError("Less than 6 GiB of GPU memory available.")
        torch.cuda.set_per_process_memory_fraction(min(1.0, 5 * 2**30 / total))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def snapshots(data, days):
    with np.load(data / "processed.npz") as z:
        fields = {key: z[key] for key in ("points", "barcode", "cell_types", "original_rows")}
        time = z["day"]
    return [{key: arr[time == day] for key, arr in fields.items()} for day in days]


class Endpoints:
    """Standardize expression jointly over D2 and D6. Mass remains in cell units."""

    def __init__(self, data, seed, mmd=DEFAULT_MMD):
        self.mmd = validate_mmd(mmd)
        self.data, self.seed = Path(data), seed
        self.folder = self.data / f"seed{seed}"
        for name in ("static", "refine"):
            info = json.loads((self.folder / f"{name}.json").read_text())
            spec = dict(beta_static=1, joint_mmd="count", mmd_multiplier=self.mmd)
            if info["settings"] != spec or info["seed"] != seed:
                raise ValueError(
                    f"Expected MMD x{self.mmd} with the fixed growth prior in {self.folder}"
                )
        first, last = snapshots(self.data, (2, 6))
        self.a, self.b = first["barcode"], last["barcode"]
        self.ids = np.intersect1d(self.a[self.a >= 0], self.b)
        self.shared = np.isin(self.a, self.ids)
        raw = np.vstack([first["points"], last["points"]])
        self.center = raw.mean(0)
        self.scale = float(np.sqrt(np.mean((raw - self.center) ** 2)))
        self.x, self.y = [(snap["points"] - self.center) / self.scale for snap in (first, last)]
        self.g = np.load(self.folder / "growth.npz")["growth"]
        self.keep = np.flatnonzero(self.g > 0)
        self.p = sparse.load_npz(self.folder / "coupling.npz").tocsr()
        self.p.sum_duplicates()
        self.p.eliminate_zeros()
        self.p.sort_indices()
        if (
            (self.p.data <= 0).any()
            or (self.g < 0).any()
            or self.p.shape != (len(self.x), len(self.y))
        ):
            raise ValueError("Invalid source/target masses or coupling shape.")
        np.testing.assert_allclose(self.p.sum(1).A1, self.g, atol=1e-13, rtol=1e-11)
        np.testing.assert_allclose(self.p.sum(0).A1, 1, atol=1e-12, rtol=0)
        for c in self.ids:
            np.testing.assert_allclose(
                self.g[self.a == c].sum(), (self.b == c).sum(), rtol=0, atol=1e-8
            )
        with np.load(self.data / "larry_centers.npz") as z:
            self.centers, self.labels = z["centers"], z["ids"]
        for k in range(K):
            np.testing.assert_allclose(
                self.centers[k], self.y[self.labels == k].mean(0), atol=1e-9, rtol=0
            )

    def probabilities(self, rows):
        q = self.p[rows] @ np.eye(K)[self.labels]
        positive = self.g[rows] > 0
        q[positive] /= q[positive].sum(1, keepdims=True)
        np.testing.assert_allclose(q.sum(1), positive.astype(float), atol=1e-12)
        return q

    def raw(self, x):
        return x.detach().cpu().numpy() * self.scale + self.center

    def signatures(self):
        paths = [
            self.folder / n for n in ("frame.pt", "coupling.npz", "growth.npz", "balanced.npz")
        ]
        paths.extend([self.data / "larry_centers.npz", self.data / "processed.npz"])
        return {p.name: sha(p) for p in paths}
