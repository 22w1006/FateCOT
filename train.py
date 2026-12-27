"""Train the two matched 5×256 velocity networks and the zero-mass residuals."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

from coupling import load_static
from model import ARCHITECTURE, SpatialTeacher, make_network
from utils import BATCH, EPOCH_STEPS, SEEDS, A, Endpoints, add_mmd, run_root, setup, sha, write_json

BLOCK = 8
FILES = {"strong": "E.pt", "latent": "latent.pt"}


class EdgeSampler:
    """Sample a sparse joint distribution and independent uniform times."""

    def __init__(self, plan, seed):
        plan = plan.tocsr()
        plan.sum_duplicates()
        plan.eliminate_zeros()
        plan.sort_indices()
        self.edges = plan.tocoo()
        if not len(plan.data) or not np.all(plan.data > 0):
            raise ValueError("Expected positive edges")
        self.cdf = np.cumsum(self.edges.data)
        self.cdf /= self.cdf[-1]
        self.rng = np.random.default_rng(seed)

    def draw(self):
        draws = self.rng.random((BLOCK, 2, BATCH))
        keys = self.cdf.searchsorted(draws[:, 0].ravel(), side="right")
        return (
            self.edges.row[keys],
            self.edges.col[keys],
            torch.from_numpy(draws[:, 1].reshape(-1, 1)),
        )


class Batches:
    """Sample coupling edges, pull back the paths, then add noise and mass weights."""

    def __init__(self, d, device):
        self.d = d
        self.x, self.y, self.g = map(torch.from_numpy, (d.x, d.y, d.g))
        self.z = torch.from_numpy(d.centers[d.labels])
        frame, norm = load_static(d.folder)
        for k in ("center", "scale"):
            np.testing.assert_allclose(norm[k], getattr(d, k), atol=1e-13, rtol=0)
        self.teacher = SpatialTeacher(frame, device)
        base = sparse.load_npz(d.folder / "balanced.npz").tocsr()
        # Auxiliary motion for rows with G=0. Their mass never enters P.
        extra = sparse.diags((d.g == 0) / base.sum(1).A1) @ base
        self.samples = {
            "latent": EdgeSampler(d.p, d.seed),
            "zero": EdgeSampler(extra, d.seed + 10000),
        }
        self.generators = {
            k: torch.Generator().manual_seed(d.seed + 42000 + int(k == "zero"))
            for k in self.samples
        }

    def perturb(self, phase, draws, x, v, t):
        noise = torch.cat(
            [torch.randn((BLOCK * BATCH, 50), generator=self.generators[phase]) for _ in draws]
        )
        x = x + (4 * A * t * (1 - t)) * noise
        # Forward SDE drift: sigma'(t) - D(t)/(2 sigma(t)) = 4A(1-2t) - 4A.
        # The noise-free evaluation control bypasses this entire transform.
        v = v - (8 * A * t) * noise
        return x, v

    @torch.no_grad()
    def get(self, phase):
        draws = [self.samples[phase].draw() for _ in range(2)]
        i, j = [np.concatenate(v) for v in zip(*[a[:2] for a in draws])]
        t = torch.cat([a[2] for a in draws])
        x, v = self.teacher(self.x[i], self.y[j], t)
        x, v = self.perturb(phase, draws, x, v, t)
        g = self.g[i, None]
        if phase == "zero":
            assert (g == 0).all()
            w = (1 - t) * float((self.d.g == 0).sum() / self.d.g.sum())
            rate = torch.zeros_like(w)
            code = torch.zeros_like(x)
        else:
            assert (g > 0).all()
            w = g.pow(t) / g
            rate = g.log()
            code = self.z[j]
        return torch.cat([x, t, code, v, w, rate], 1).reshape(2 * BLOCK, BATCH, -1)


class Learner:
    """Perform one Adam step on the drift and auxiliary rate, or fit the residual alone."""

    def __init__(self, seed, arm, base, device, lr):
        self.cond = arm == "latent"
        self.base = base
        self.net = (
            make_network(seed, self.cond) if base is None else make_network(seed + 2, residual=True)
        ).to(device)
        self.params = list(self.net.parameters())
        if base is None:
            # Preserve joint gradient clipping from the published training objective.
            # This auxiliary regressor is discarded after training.
            self.rate = make_network(seed + 1, scalar=True).to(device)
            self.params += list(self.rate.parameters())
        else:
            base.requires_grad_(False).eval()
            with torch.no_grad():
                self.net[-1].weight.zero_()
                self.net[-1].bias.zero_()
        self.opt = torch.optim.Adam(
            self.params, lr=lr, capturable=device == "cuda", foreach=device == "cuda"
        )

    def step(self, data):
        x, v, w, r = data[:, :51], data[:, 101:151], data[:, 151:152], data[:, 152:153]
        xz = data[:, :101] if self.cond else x
        if self.base is None:
            err = (self.net(xz) - v).square().sum(1, keepdim=True) + (self.rate(x) - r).square()
        else:
            err = (self.net(x) + self.base(xz) - v).square().sum(1, keepdim=True)
        loss = (w * err).mean() / 50
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, 10.0)
        self.opt.step()
        return loss.detach()


def stage(bat, base, history, device, steps=EPOCH_STEPS):
    """Train both variants on the same samples, with a fresh cosine schedule per stage."""
    phase = "latent" if base is None else "zero"
    lr = torch.tensor(0.001, device=device)
    arms = ("strong", "latent")
    nets = {a: Learner(bat.d.seed, a, None if base is None else base[a], device, lr) for a in arms}
    sample = torch.empty((BATCH, 153), device=device)
    cosine = 0.001 * (0.01 + 0.99 * (1 + np.cos(np.pi * np.arange(steps) / (steps - 1))) / 2)
    schedule = torch.from_numpy(cosine).to(device)

    def update():
        return torch.stack([net.step(sample) for net in nets.values()])

    for start in range(0, steps, 2 * BLOCK):
        block = bat.get(phase).to(device)
        for i, s in enumerate(block):
            n = start + i
            sample.copy_(s)
            lr.copy_(schedule[n])
            if device == "cpu" or n < 8:
                loss = update()
            else:
                if n == 8:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        loss = update()
                graph.replay()
        if start == 0 or (start + 2 * BLOCK) % 2000 == 0:
            values = loss.tolist()
            assert np.isfinite(values).all()
            history.append(dict(phase=phase, step=start + 2 * BLOCK, **dict(zip(nets, values))))
            print(bat.d.seed, history[-1], flush=True)
    for net in nets.values():
        assert int(net.opt.state[net.params[0]]["step"]) == steps
        assert all(torch.isfinite(p).all() for p in net.params)
    return {a: net.net for a, net in nets.items()}


def train(d, out, device):
    out.mkdir(parents=True, exist_ok=True)
    mark = out / "trained.json"
    if mark.exists():
        verify(d, out)
        return
    start = time.monotonic()
    bat = Batches(d, device)
    history = []
    base = stage(bat, None, history, device)
    extra = stage(bat, base, history, device)
    hashes = {}
    for arm, net in base.items():
        tmp = out / (FILES[arm] + ".part")
        torch.save(
            dict(
                dataset="larry",
                seed=d.seed,
                arm=arm,
                steps=EPOCH_STEPS,
                base=net.state_dict(),
                residual=extra[arm].state_dict(),
            ),
            tmp,
        )
        tmp.replace(out / FILES[arm])
        hashes[FILES[arm]] = sha(out / FILES[arm])
    write_json(
        mark,
        dict(
            seed=d.seed,
            arm="log",
            condition="both",
            batch=BATCH,
            steps=EPOCH_STEPS,
            plan=sha(d.folder / "coupling.npz"),
            inputs=d.signatures(),
            architecture=ARCHITECTURE,
            parameters={
                arm: [sum(p.numel() for p in net.parameters()) for net in (base[arm], extra[arm])]
                for arm in FILES
            },
            history=history,
            checkpoints=hashes,
            seconds=time.monotonic() - start,
        ),
    )


def verify(d, out):
    info = json.loads((out / "trained.json").read_text())
    expected = set(FILES.values())
    if info.get("architecture") != ARCHITECTURE or info.get("parameters") != {
        "strong": [289330, 14898],
        "latent": [302130, 14898],
    }:
        raise ValueError(f"Expected 5×256 velocities and 3×64 residuals in {out}")
    if (info["seed"], info["steps"], info["batch"]) != (d.seed, EPOCH_STEPS, BATCH):
        raise ValueError(f"Unexpected training schedule in {out}")
    if info["arm"] != "log" or info["condition"] != "both":
        raise ValueError(f"Unexpected mass law or condition in {out}")
    if info["inputs"] != d.signatures() or info["plan"] != sha(d.folder / "coupling.npz"):
        raise ValueError(f"Data and checkpoints do not match in {out}")
    if set(info["checkpoints"]) != expected or not all(
        sha(out / f) == h for f, h in info["checkpoints"].items()
    ):
        raise ValueError(f"A checkpoint has changed in {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_mmd(p)
    p.add_argument("--data", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    args = p.parse_args()
    root = run_root(args.mmd)
    args.data = args.data or root / "data"
    args.out = args.out or root / "checkpoints"
    setup(args.device)
    for seed in args.seeds:
        d = Endpoints(args.data, seed, args.mmd)
        out = args.out / f"seed{seed}"
        if args.device == "cuda":
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                train(d, out, args.device)
            stream.synchronize()
            torch.cuda.empty_cache()
        else:
            train(d, out, args.device)
        verify(d, out)
        print("Verified both networks", out, flush=True)


if __name__ == "__main__":
    main()
