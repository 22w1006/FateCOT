"""Score the final coupling and its full conditional paths on LARRY, on CPU."""

import argparse
from pathlib import Path

import numpy as np
import ot
import pandas as pd
import torch
from scipy import sparse
from scipy.spatial.distance import cdist
from scipy.special import rel_entr
from threadpoolctl import threadpool_limits

from coupling import StaticSettings, check_inputs, load_static
from metrics import type_probabilities
from utils import DEFAULT_MMD, SEEDS, Endpoints, add_mmd, run_root, snapshots


def js(p, q):
    mid = (p + q) / 2
    return (rel_entr(p, mid) + rel_entr(q, mid)).sum(axis=-1) / 2


def w2_squared(points, probabilities, observed):
    cost = cdist(points, observed, "sqeuclidean")
    if len(observed) == 1:
        return probabilities @ cost[:, 0]
    value, log = ot.emd2(probabilities, [], cost, numItermax=10_000_000, log=True)
    if log["warning"]:
        raise ArithmeticError(log["warning"])
    return value


def sliced(points, mass, observed, directions):
    """Integrate weighted projection quantiles with extended-precision CDF knots."""
    target = np.sort(observed @ directions, axis=0)
    q = np.arange(1, len(target) + 1, dtype=np.longdouble) / len(target)
    cost = []
    for lo in range(0, directions.shape[1], 8):
        projections = points @ directions[:, lo : lo + 8]
        for i, v in enumerate(projections.T):
            order = np.argsort(v)
            p = np.cumsum(mass[order], dtype=np.longdouble)
            p /= p[-1]
            cuts = np.unique(np.concatenate(([0], p, q)))
            a = v[order[np.searchsorted(p, cuts[1:])]]
            b = target[np.searchsorted(q, cuts[1:]), lo + i]
            cost.append(np.diff(cuts) @ np.square(a - b))
    return float(np.sqrt(np.mean(cost)))


def midpoint(d):
    """Pull back every edge at t=1/2, including motion of sources with zero D6 mass."""
    edges = d.p.tocoo()
    zero = np.flatnonzero(d.g == 0)
    aux = sparse.load_npz(d.folder / "balanced.npz").tocsr()[zero]
    tail = aux.tocoo()
    rows = np.r_[edges.row, zero[tail.row]]
    cols = np.r_[edges.col, tail.col]
    q = np.r_[edges.data / d.g[edges.row], tail.data / aux.sum(1).A1[tail.row]]
    np.testing.assert_allclose(np.bincount(rows, weights=q), 1, rtol=0, atol=1e-9)
    mass = q * np.where(d.g > 0, np.sqrt(d.g), 0.5)[rows]

    # Solve z + S(z) = S(x_i) + y_j with one shared factorization.
    frame, _ = load_static(d.folder)
    sx = frame.S(torch.from_numpy(d.x))
    y = torch.from_numpy(d.y)
    inverse = torch.linalg.inv(torch.eye(d.x.shape[1]) + frame.A).T
    lower = 2 * frame.m_A - frame.budget
    points = np.empty((len(rows), d.x.shape[1]))
    for start in range(0, len(rows), 8192):
        block = slice(start, start + 8192)
        target = sx[rows[block]] + y[cols[block]]
        rhs = target - frame.translation
        z = rhs @ inverse
        for _ in range(frame.inverse_max_iter):
            updated = (rhs - frame.residual(z)) @ inverse
            change = (updated - z).norm(dim=1).max()
            z = updated
            if change < 1e-12:
                break
        error = (z + frame.S(z) - target).norm(dim=1).max() / lower
        if not error < 1e-10:
            raise ArithmeticError(f"Uncertified pullback position: {error}")
        points[block] = d.raw(z)
    return points, rows, mass


class Reference:
    """Weight clone-level discrepancies by observed cells on the evaluation day."""

    def __init__(self, snapshot, ids, day, directions, details=None):
        self.details = details
        self.day, self.ids, self.directions = day, ids, directions
        self.points = snapshot["points"]
        _, self.codes = np.unique(snapshot["cell_types"], return_inverse=True)
        self.direct = np.eye(self.codes.max() + 1)[self.codes]
        self.cells = [np.flatnonzero(snapshot["barcode"] == c) for c in ids]
        self.counts = np.array(list(map(len, self.cells)))
        self.seen = self.counts > 0
        self.truth = np.stack([self.direct[i].mean(0) for i in self.cells if len(i)])
        if day == 6:
            self.soft = type_probabilities(self.points, self.points, self.codes, "cpu")

    def record(self, seed, stage, distance, total, masses, costs, predicted, **extra):
        n = self.counts
        p, q = masses / masses.sum(), n / n.sum()
        weights = q[self.seen]
        divergence = js(predicted, self.truth)
        if self.details is not None:
            # Keep all 422 clones for abundance. Expression metrics require observations.
            frame = pd.DataFrame(
                dict(
                    method="fc4",
                    seed=seed,
                    stage=stage,
                    day=self.day,
                    clone=self.ids,
                    n_obs=n,
                    n_pred=masses,
                )
            )
            frame.loc[self.seen, "w2sq"] = costs
            frame.loc[self.seen, "js"] = divergence
            for key, values in extra.items():
                frame.loc[self.seen, key] = values
            self.details.append(frame)
        return dict(
            method="count",
            seed=seed,
            stage=stage,
            day=self.day,
            t=(self.day - 2) / 4,
            sw2=distance,
            w2=np.sqrt(weights @ costs),
            js=weights @ divergence,
            mae=q @ abs(masses - n),
            count=total,
            clone_count=masses.sum(),
            obs_count=masses[self.seen].sum(),
            tv=0.5 * abs(p - q).sum(),
            share_js=js(p, q),
            **{k: weights @ v for k, v in extra.items()},
            phase="fixed",
        )

    def endpoint(self, d):
        """The coupling reads D6 types directly. The D6 path uses 15-NN probabilities."""
        ix = np.flatnonzero(d.shared)
        group = sparse.csr_matrix(
            (np.ones(len(ix)), (np.searchsorted(self.ids, d.a[ix]), ix)),
            shape=(len(self.ids), len(d.a)),
        )
        block = (group @ d.p).toarray()
        mass = block.sum(1)
        np.testing.assert_allclose(mass, self.counts, rtol=0, atol=1e-9)
        p = block / mass[:, None]
        y = p @ self.direct
        costs, same = [], []
        for w, cells in zip(p, self.cells):
            use = w > 0
            costs.append(w2_squared(self.points[use], w[use], self.points[cells]))
            same.append(w[cells].sum())
        columns = d.p.sum(0).A1
        distance = sliced(self.points, columns, self.points, self.directions)
        args = distance, columns.sum(), mass, np.array(costs)
        yield self.record(
            d.seed,
            "coupling",
            *args,
            y,
            same_barcode=np.array(same),
            type_support=(y * (self.truth > 0)).sum(1),
        )
        yield self.record(d.seed, "CP", *args, p @ self.soft)

    def intermediate(self, d):
        """Score all cells for SW2. Only observed clones need classification."""
        points, rows, mass = midpoint(d)
        selected = np.flatnonzero(np.isin(d.a[rows], self.ids[self.seen]))
        codes = d.a[rows[selected]]
        soft = type_probabilities(points[selected], self.points, self.codes, "cpu")
        source = np.bincount(rows, weights=mass, minlength=len(d.a))
        counts = np.array([source[d.a == c].sum() for c in self.ids])
        costs, predicted = [], []
        for c, cells in zip(self.ids, self.cells):
            if len(cells):
                use = codes == c
                ix = selected[use]
                w = mass[ix] / mass[ix].sum()
                costs.append(w2_squared(points[ix], w, self.points[cells]))
                predicted.append(w @ soft[use])
        return self.record(
            d.seed,
            "CP",
            sliced(points, mass, self.points, self.directions),
            source.sum(),
            counts,
            np.array(costs),
            np.stack(predicted),
        )


def score(data=None, mmd=DEFAULT_MMD, details=None):
    """Read the three endpoint fits and evaluate the released protocol in float64."""
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        with threadpool_limits(1), torch.no_grad():
            return _score(Path(data or run_root(mmd) / "data"), mmd, details)
    finally:
        torch.set_default_dtype(previous)


def _score(data, mmd, details):
    check_inputs(data, SEEDS, StaticSettings(mmd))
    first, middle, terminal = snapshots(data, (2, 4, 6))
    left = first["barcode"]
    ids = np.intersect1d(left[left >= 0], terminal["barcode"])
    with np.load(data / "directions.npz") as z:
        directions = z["directions"]
    assert directions.shape == (50, 128)
    mid = Reference(middle, ids, 4, directions, details)
    end = Reference(terminal, ids, 6, directions, details)
    records = []
    for seed in SEEDS:
        d = Endpoints(data, seed, mmd)
        records.extend(end.endpoint(d))
        records.append(mid.intermediate(d))
    table = pd.DataFrame(records)
    return table[[c for c in table if c != "phase"] + ["phase"]]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    add_mmd(cli)
    cli.add_argument("--data", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--clones", type=Path, help="Also save the clone-level static records.")
    args = cli.parse_args()
    torch.set_num_threads(1)
    args.out = args.out or run_root(args.mmd) / "data" / "static_scores.csv"
    details = [] if args.clones else None
    table = score(args.data, args.mmd, details)
    if args.clones:
        args.clones.parent.mkdir(exist_ok=True, parents=True)
        pd.concat(details, ignore_index=True).to_csv(args.clones, index=False)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    table.to_csv(args.out, index=False)
    print(
        table.groupby(["stage", "day"])[["sw2", "w2", "js", "mae", "tv", "count", "clone_count"]]
        .mean()
        .to_string()
    )
