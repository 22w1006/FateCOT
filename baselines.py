"""Train, replay and verify LARRY CFM baselines and FateCOT4 ODE controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from torch.func import jvp

from coupling import load_static
from metrics import evaluate
from model import FateCOT4, make_network
from train import Batches, stage
from utils import (
    BATCH,
    EPOCH_STEPS,
    ROOT,
    SEEDS,
    STEPS,
    Endpoints,
    asset_dir,
    setup,
    sha,
    write_json,
)

OUTPUT = ROOT / "build" / "baselines"
BALANCED = ("ot", "lineage", "moslin", "cospar", "mmd")
CONTROLS = ("fc4_ode", "fc4_ode_no_z")
DENSE = ("moslin", "cospar")
CASES = (2717, 2437, 1438, 4868, 4178, 3400)
SHAPE = (20456, 10285)


# Sampling. Dense plans use the exact edge sequence queried in each original fit.
def sampling_digest(d, method, inputs):
    if method in DENSE:
        with np.load(inputs / f"{method}_seed{d.seed}.npz") as z:
            return str(z["plan_sha256"])
    return sha(d.folder / "balanced.npz" if method == "mmd" else inputs / f"{method}.npz")


def sparse_quantiles(plan):
    """Normalize CSR weights in row-major order, retaining all positive entries."""
    p = sparse.load_npz(plan).tocsr()
    p.sum_duplicates()
    p.eliminate_zeros()
    p.sort_indices()
    if p.shape != SHAPE or p.data.min() < 0:
        raise ValueError(f"Unexpected coupling: {plan}")
    np.cumsum(p.data, out=p.data)
    p.data /= p.data[-1]

    def quantiles(u):
        i = p.data.searchsorted(u, side="right")
        row = p.indptr.searchsorted(i, side="right") - 1
        return row * SHAPE[1] + p.indices[i]

    return quantiles


def draws(seed):
    # Each update draws batch pairs, then batch times. The original probe
    # draws used a separate generator and did not affect optimization.
    return np.random.default_rng(seed).random((EPOCH_STEPS, 2, BATCH))


def pack(method, plan, dest):
    """Optional re-export from an original Moslin flat CDF or CoSpar CSR map."""
    dest.mkdir(parents=True, exist_ok=True)
    checksum = sha(plan)
    if method == "moslin":
        cdf = np.load(plan, mmap_mode="r")
        if cdf.shape != (np.prod(SHAPE),) or cdf[-1] != 1:
            raise ValueError(f"Unexpected CDF: {plan}")

        def quantiles(u):
            return cdf.searchsorted(u, side="right")

    else:
        quantiles = sparse_quantiles(plan)
    for seed in SEEDS:
        inputs = draws(seed)
        u = inputs[:, 0].ravel()
        order = np.argsort(u)
        flat = quantiles(u[order])
        if flat[-1] >= np.prod(SHAPE) or np.any(flat[1:] < flat[:-1]):
            raise ValueError("Nonmonotonic or out-of-bounds indices")
        path = dest / f"{method}_seed{seed}.npz"
        np.savez_compressed(
            path,
            seed=seed,
            method=method,
            shape=SHAPE,
            plan_sha256=checksum,
            delta=np.diff(flat, prepend=0).astype(np.uint32),
        )
        i, j, t = training_pairs(method, seed, dest)
        np.testing.assert_array_equal(t, inputs[:, 1])
        # Independent uncompressed check including every sampled pair.
        np.testing.assert_array_equal((i * SHAPE[1] + j).ravel(), quantiles(u))
        print(method, seed, checksum, path.stat().st_size, flush=True)


def training_pairs(method, seed, inputs, balanced=None):
    """Return full [steps, batch] arrays of D2 indices, D6 indices and times."""
    stream = draws(seed)
    u = stream[:, 0].ravel()
    if method in DENSE:
        with np.load(inputs / f"{method}_seed{seed}.npz") as z:
            if z["method"] != method or z["seed"] != seed or tuple(z["shape"]) != SHAPE:
                raise ValueError("Wrong method, seed or shape in replay file")
            if z["delta"].shape != u.shape:
                raise ValueError("Wrong number of pairs in replay file")
            # Sorted quantile indices were delta-coded. Restore the training order.
            flat = np.empty(len(u), dtype=np.int64)
            flat[np.argsort(u)] = z["delta"].cumsum(dtype=np.int64)
    else:
        plan = balanced if method == "mmd" else inputs / f"{method}.npz"
        flat = sparse_quantiles(plan)(u)
    if flat.min() < 0 or flat.max() >= np.prod(SHAPE):
        raise ValueError("Endpoint index out of range")
    i, j = np.divmod(flat.reshape(EPOCH_STEPS, BATCH), SHAPE[1])
    return i, j, stream[:, 1].copy()


# Training. The five baseline velocities use CPU. ODE controls share the SDE trainer.
def flow_loss(net, frame, x, y, t):
    """The balanced COT-MMD objective penalizes the pulled-back Jacobian residual."""
    if frame is None:
        xt = (1 - t) * x + t * y
        return (net(torch.cat((xt, t), 1)) - (y - x)).square().mean()
    start = frame.S(x)
    xt, _ = frame.inverse(t, (1 - t) * start + t * y)
    v = net(torch.cat((xt, t), 1))
    _, jv = jvp(lambda p: frame.phi(t, p), (xt,), (v,))
    return (jv + frame.dt_phi(t, xt) - (y - start)).square().mean()


def updates(d, method, net, steps, inputs):
    """Yield loss, gradient norm and LR at each update of the canonical schedule."""
    i, j, ts = training_pairs(method, d.seed, inputs, balanced=d.folder / "balanced.npz")
    x, y = torch.from_numpy(d.x), torch.from_numpy(d.y)
    frame = None
    if method == "mmd":
        # COT-MMD and FateCOT4 have distinct frozen deformations.
        frame, norm = load_static(inputs / f"mmd_seed{d.seed}")
        np.testing.assert_allclose(norm["center"], d.center, atol=1e-13, rtol=0)
        if norm["scale"] != d.scale:
            raise ValueError("Incorrect normalization in the COT-MMD frame")
        frame.audit()
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    for s in range(steps):
        fraction = s / (EPOCH_STEPS - 1)
        lr = 0.001 * (0.01 + 0.99 * (1 + np.cos(np.pi * fraction)) / 2)
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        value = flow_loss(net, frame, x[i[s]], y[j[s]], torch.from_numpy(ts[s, :, None]))
        value.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0, error_if_nonfinite=True)
        opt.step()
        if (s + 1) % 1000 == 0:
            print(method, d.seed, s + 1, float(value.detach()), flush=True)
        yield float(value.detach()), float(grad), lr


def fit_balanced(d, method, dest):
    inputs = asset_dir("baselines") / "inputs"
    net = make_network(d.seed)
    log = np.array(list(updates(d, method, net, EPOCH_STEPS, inputs)))
    np.savez(dest / "training.npz", loss=log[:, 0], gradient=log[:, 1], lr=log[:, 2])
    digest = sampling_digest(d, method, inputs)
    signature = dict(
        method=method,
        seed=d.seed,
        hidden=[256] * 5,
        batch=BATCH,
        steps=EPOCH_STEPS,
        sampling=digest,
    )
    for name in ("processed.npz", "directions.npz"):
        signature[name] = sha(d.data / name)
    route = "pullback" if method == "mmd" else "straight"
    torch.save(
        dict(
            state_dict={"v_net." + k: v for k, v in net.state_dict().items()},
            config=dict(model_seed=d.seed, hidden_dims=signature["hidden"]),
            norm=dict(center=d.center.tolist(), scale=d.scale),
            path=route,
            coupling_sha256=digest,
        ),
        dest / "model.pt",
    )
    write_json(
        dest / "fit.json",
        dict(
            signature=signature,
            model=sha(dest / "model.pt"),
            history_sha=sha(dest / "training.npz"),
            selected_step=EPOCH_STEPS,
            teacher_unchanged=True,
            parameters=sum(p.numel() for p in net.parameters()),
        ),
    )


class CleanBatches(Batches):
    def perturb(self, phase, draws, x, v, t):
        # No artificial noise and no forward SDE drift correction.
        return x, v


def fit_control(d, dest, device):
    batches = CleanBatches(d, device)
    history = []
    base = stage(batches, None, history, device)
    residual = stage(batches, base, history, device)
    hashes = {}
    for arm, net in base.items():
        path = dest / (arm + ".pt")
        torch.save(
            dict(
                dataset="larry",
                seed=d.seed,
                arm=arm,
                steps=EPOCH_STEPS,
                base=net.state_dict(),
                residual=residual[arm].state_dict(),
            ),
            path,
        )
        hashes[path.name] = sha(path)
    signature = dict(seed=d.seed, mmd=4, inputs=d.signatures(), steps=EPOCH_STEPS, noise=0)
    write_json(dest / "ode.json", dict(signature=signature, hashes=hashes, history=history))


def train(args):
    for method in args.methods:
        device = args.ode_device if method == "ode" else "cpu"
        setup(device)
        for seed in args.seeds:
            d = Endpoints(ROOT / "data", seed, 4)
            dest = args.out / method / f"seed{seed}"
            dest.mkdir(exist_ok=True, parents=True)
            if any(dest.iterdir()):
                raise FileExistsError(f"Choose a fresh --out. Existing run: {dest}")
            if method != "ode":
                fit_balanced(d, method, dest)
            elif device == "cuda":
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    fit_control(d, dest, device)
                stream.synchronize()
                torch.cuda.empty_cache()
            else:
                fit_control(d, dest, device)


# Prediction. Every method uses 200 RK4 steps in the same 50-dimensional PC space.
def load_velocity(d, method, folder, device):
    if method in CONTROLS:
        folder = folder / "ode" / f"seed{d.seed}"
        info = json.loads((folder / "ode.json").read_text())
        key = dict(seed=d.seed, mmd=4, inputs=d.signatures(), steps=EPOCH_STEPS, noise=0)
        arm = "latent" if method == "fc4_ode" else "strong"
        path = folder / f"{arm}.pt"
        if info["signature"] != key or info["hashes"][path.name] != sha(path):
            raise ValueError(f"Unexpected control fit: {path}")
        return FateCOT4.from_checkpoint(path, d.seed, device, arm)
    folder = folder / method / f"seed{d.seed}"
    info = json.loads((folder / "fit.json").read_text())
    expected = dict(method=method, seed=d.seed, steps=EPOCH_STEPS, batch=BATCH, hidden=[256] * 5)
    for name in ("processed.npz", "directions.npz"):
        expected[name] = sha(d.data / name)
    if any(info["signature"][key] != x for key, x in expected.items()):
        raise ValueError(f"Incorrect run metadata: {folder}")
    if info["model"] != sha(folder / "model.pt") or info["history_sha"] != sha(
        folder / "training.npz"
    ):
        raise ValueError(f"Changed files: {folder}")
    saved = torch.load(folder / "model.pt", weights_only=True, map_location="cpu")
    if (
        saved["coupling_sha256"] != info["signature"]["sampling"]
        or saved["norm"]["scale"] != d.scale
    ):
        raise ValueError(f"Incorrect coupling or normalization: {folder}")
    np.testing.assert_allclose(d.center, saved["norm"]["center"], rtol=0, atol=1e-13)
    net = make_network(d.seed)
    net.load_state_dict(
        {k[6:]: v for k, v in saved["state_dict"].items() if k.startswith("v_net.")}
    )
    net.eval().requires_grad_(False).to(device)

    def velocity(x, t, z, nzero):
        return net(torch.cat((x, x.new_full((len(x), 1), t)), dim=1))

    return velocity


def initial(d, method, examples_only):
    """Expand conditional ODE paths by destination; always put extinct rows last."""
    rows = np.arange(len(d.x))
    if examples_only:
        rows = rows[np.isin(d.a, CASES)]
    if method in BALANCED:
        return rows, np.ones(len(rows)), np.full(len(rows), -1), 0
    zero = rows[d.g[rows] == 0]
    pos = rows[d.g[rows] > 0]
    if method == "fc4_ode":
        q = d.probabilities(pos)
        i, c = np.nonzero(q)
        return (
            np.r_[pos[i], zero],
            np.r_[q[i, c], np.ones(len(zero))],
            np.r_[c, np.full(len(zero), len(d.centers))],
            len(zero),
        )
    return np.r_[pos, zero], np.ones(len(rows)), np.full(len(rows), -1), len(zero)


@torch.no_grad()
def integrate(d, method, weights, device, examples_only=False):
    """Return RK4 trajectories and D4/D6 clouds in original LARRY PC units."""
    velocity = load_velocity(d, method, weights, device)
    row, prob, code, nzero = initial(d, method, examples_only)
    z = None
    if method == "fc4_ode":
        z = torch.as_tensor(np.vstack((d.centers, np.zeros(50)))[code], device=device)
    x = torch.as_tensor(d.x[row], device=device)
    pick = np.flatnonzero(np.isin(d.a[row], CASES))
    indices = torch.as_tensor(pick, device=device)
    trace = [x[indices]]
    h = 1.0 / STEPS
    clouds = []
    for j in range(STEPS):
        if method in BALANCED:
            half, offset = divmod(j, STEPS // 2)
            t = 0.5 * half + offset * h
        else:
            t = j / STEPS
        k1 = velocity(x, t, z, nzero)
        k2 = velocity(x + h * k1 / 2, t + h / 2, z, nzero)
        k3 = velocity(x + h * k2 / 2, t + h / 2, z, nzero)
        k4 = velocity(x + h * k3, t + h, z, nzero)
        v = k1 + 2 * k2 + 2 * k3 + k4
        x = x + (h * v / 6 if method in BALANCED else (h / 6) * v)
        trace.append(x[indices])
        if j + 1 in (STEPS // 2, STEPS):
            s = (j + 1) / STEPS
            mass = np.ones(len(d.g)) if method in BALANCED else np.where(d.g > 0, d.g**s, 1 - s)
            w = mass[row] * prob
            if not examples_only:
                np.testing.assert_allclose(
                    np.bincount(row, weights=w, minlength=len(d.g)), mass, atol=1e-12
                )
            keep = w > 0
            clouds.append((d.raw(x)[keep], row[keep], w[keep]))
    paths = dict(
        x=d.raw(torch.stack(trace, 1)),
        row=row[pick],
        code=code[pick],
        prob=prob[pick],
        clone=d.a[row[pick]],
        g=np.ones(len(pick)) if method in BALANCED else d.g[row[pick]],
    )
    return paths, clouds


def predict(args):
    weights = args.weights or asset_dir("baselines") / "weights"
    setup(args.device)
    kind = "examples" if args.examples_only else "predictions"
    for seed in args.seeds:
        d = Endpoints(ROOT / "data", seed, 4)
        for method in args.methods:
            dest = args.out / kind / method / f"seed{seed}"
            dest.mkdir(exist_ok=True, parents=True)
            print(method, seed, dest, flush=True)
            paths, clouds = integrate(d, method, weights, args.device, args.examples_only)
            np.savez_compressed(dest / "paths.npz", **paths)
            if args.examples_only:
                continue
            scores, clones = [], []
            for day, (x, row, w) in zip((4, 6), clouds):
                record, detail, fates = evaluate(d, day, x, row, w, args.device, method)
                scores.append(record)
                clones.extend(detail)
                np.savez_compressed(dest / f"fates_{day}.npz", **fates)
                np.savez(dest / f"positions_{day}.npz", x=x, row=row, weight=w)
            pd.DataFrame(scores).to_csv(dest / "scores.csv", index=False)
            pd.DataFrame(clones).to_csv(dest / "clones.csv", index=False)


# Numerical verification against archived coordinates and optimizer histories.
def check_paths(d, method, reference, weights):
    paths, _ = integrate(d, method, weights, "cpu", examples_only=True)
    key = f"{method}_{d.seed}"
    rows = reference["rows"]
    codes = reference[key + "_z"] if method in CONTROLS else np.full_like(rows, -1)
    selected = [
        np.flatnonzero((paths["row"] == i) & (paths["code"] == c)).item()
        for i, c in zip(rows, codes)
    ]
    actual = paths["x"][selected][:, [0, STEPS // 2, STEPS]].transpose(1, 0, 2)
    np.testing.assert_allclose(actual, reference[key], atol=1e-9, rtol=1e-11)
    return np.abs(actual - reference[key]).max()


def check_updates(d, method, inputs, weights):
    folder = weights / method / f"seed{d.seed}"
    digest = sampling_digest(d, method, inputs)
    if digest != json.loads((folder / "fit.json").read_text())["signature"]["sampling"]:
        raise ValueError(f"Unexpected training pairs for {method} seed {d.seed}")
    log = np.array(list(updates(d, method, make_network(d.seed), 3, inputs)))
    with np.load(folder / "training.npz") as z:
        expected = np.column_stack([z[k][:3] for k in ["loss", "gradient", "lr"]])
    np.testing.assert_allclose(log, expected, atol=1e-11, rtol=1e-11)


def verify(args):
    setup("cpu")
    assets = asset_dir("baselines")
    inputs, weights = assets / "inputs", assets / "weights"
    with np.load(inputs / "checkpoints_reference.npz") as ref:
        for seed in args.seeds:
            d = Endpoints(ROOT / "data", seed, 4)
            for method in BALANCED + CONTROLS:
                error = check_paths(d, method, ref, weights)
                if args.training and method in BALANCED:
                    check_updates(d, method, inputs, weights)
                print(f"seed={seed} {method:14s} max_abs_error={error:.3g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train", help="Fit each selected method on its published pairs.")
    run = commands.add_parser("predict", help="Simulate from saved or retrained weights.")
    check = commands.add_parser("verify", help="Replay published trajectories on CPU.")
    export = commands.add_parser("pack", help="Export training edges from an external full plan.")

    for cmd in (fit, run, check):
        cmd.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    for cmd, methods in ((fit, (*BALANCED, "ode")), (run, BALANCED + CONTROLS)):
        cmd.add_argument("--methods", nargs="+", choices=methods, default=methods)

    fit.add_argument("--out", type=Path, default=OUTPUT / "weights")
    fit.add_argument(
        "--ode-device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Only the FateCOT4 ODE training phases use this device.",
    )
    run.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run.add_argument("--weights", type=Path, help="Override the bundled weight directory.")
    run.add_argument("--out", type=Path, default=OUTPUT)
    run.add_argument("--examples-only", action="store_true", help="Skip population scores.")
    check.add_argument("--training", action="store_true", help="Replay three updates per CFM run.")
    export.add_argument("method", choices=DENSE)
    export.add_argument("plan", type=Path)
    export.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "pack":
        pack(args.method, args.plan, args.out)
    else:
        {"train": train, "predict": predict, "verify": verify}[args.command](args)


if __name__ == "__main__":
    main()
