"""LARRY benchmark, observed-cell weighting and exact empirical transport scores."""

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.special import rel_entr

from utils import N, snapshots


def equal_sw2(x, y, dirs):
    """Exact empirical SW2 via the antiderivative of a sorted step quantile.

    Integrate X's quantile over each interval of width 1/m where Y is constant.
    Only m+1 index pairs are needed, even when X has several million particles.
    """
    n, m = len(x), len(y)
    assert n > 0 and m > 0 and x.dtype == y.dtype == torch.float64 and dirs.shape == (50, 128)
    grid = torch.arange(m + 1, device=x.device) * n
    ix = grid // m
    frac = (grid % m).double() / m
    costs = []
    for u in dirs.split(4, dim=1):
        a = (x @ u).T.contiguous().sort().values
        b = (y @ u).T.contiguous().sort().values
        partial = a[:, ix.clamp_max(n - 1)] * frac
        prefix = a.cumsum(1)[:, (ix - 1).clamp_min(0)]
        prefix[:, 0] = 0
        if n < m:
            prefix[:, ix == 0] = 0
        cross = ((prefix + partial).diff(dim=1) * b).sum(1) / n
        costs.append((a.square().mean(1) + b.square().mean(1) - 2 * cross))
        del a, b
    return torch.cat(costs).mean().clamp_min(0).sqrt().item()


def sw2(points, weights, observed, directions):
    """Integrate both empirical quantiles over the union of their CDF knots."""
    n, m = len(points), len(observed)
    q = torch.arange(1, m + 1, device=points.device, dtype=points.dtype) / m
    ranks = torch.arange(n + m, device=points.device)
    values = []
    for u in directions.split(8, dim=1):
        x, order = torch.sort((points @ u).T.contiguous())
        y = torch.sort((observed @ u).T.contiguous()).values
        p = weights[order].cumsum(1)
        p = p / p[:, -1:]
        knots, ix = torch.sort(torch.cat((p, q.expand(len(x), -1)), dim=1))
        # Each knot ends an interval. Count only preceding knots in each CDF.
        from_x = (ix < n).long()
        i = from_x.cumsum(1) - from_x
        j = ranks - i
        delta = x.gather(1, i.clamp_max_(n - 1)) - y.gather(1, j.clamp_max_(m - 1))
        widths = knots.diff(dim=1, prepend=knots.new_zeros((len(x), 1)))
        values.append((widths * delta.square()).sum(1))
    return torch.cat(values).mean().sqrt().item()


def js(p, q):
    mid = (p + q) / 2
    return float(0.5 * (rel_entr(p, mid) + rel_entr(q, mid)).sum())


def type_probabilities(points, target, codes, device):
    """Exact 15-NN. Correct the rare 15th/16th distance tie with cKDTree."""
    y = torch.as_tensor(target, device=device)
    base = torch.eye(codes.max() + 1, device=device)[codes]
    out = []
    for start in range(0, len(points), 1024):
        block = points[start : start + 1024]
        dist = torch.cdist(
            torch.as_tensor(block, device=device), y, compute_mode="use_mm_for_euclid_dist"
        )
        v, k = dist.topk(16, largest=False, sorted=True)
        ties = (v[:, 15] - v[:, 14] < 1e-9).cpu().numpy()
        probs = base[k[:, :15]].mean(1).cpu().numpy()
        if ties.any():
            ix = cKDTree(target).query(block[ties], k=15)[1]
            probs[ties] = np.eye(base.shape[1])[codes[ix]].mean(1)
        out.append(probs)
    return np.vstack(out)


def lineage(p, q, n, types, start_types, joint):
    """Minimum incompatible mass after pooling DC subtypes. Undifferentiated is a wildcard."""

    def branch(label):
        return "DC" if label in ("Ccr7_DC", "pDC") else label

    labels = np.array([branch(name) for name in types])
    starts = np.array([branch(name) for name in start_types])
    unknown = "Undifferentiated"
    leaves = sorted(set(labels) - {unknown})
    # All labeled fates have one possible leaf, so the min-cut reduces to the
    # total known deficit minus the wildcard mass that can cover that deficit.
    known = np.stack([labels == leaf for leaf in leaves], axis=1)
    deficit = np.maximum((p - q) @ known, 0).sum(1)
    wild = q[:, labels == unknown].sum(1)
    cost = np.maximum(deficit - wild, 0)
    observed = (starts[:, None] != unknown) & (labels[None, :] != unknown)
    coverage = joint[observed].sum()
    cross = joint[observed & (starts[:, None] != labels[None, :])].sum()
    return dict(
        min_cross=100 * np.average(cost, weights=n),
        pred_unresolved=100 * np.average(wild, weights=n),
        cross_conditional=100 * cross / coverage if coverage else None,
        coverage=100 * coverage,
    )


@torch.no_grad()
def evaluate(d, day, x, row, w, device, method, families=None, reps=None, votes=None):
    """Evaluate one whole-population cloud in unstandardized PC coordinates."""
    import ot

    start, target = snapshots(d.data, [2, day])
    y = target["points"]
    assert x.shape == (len(w), 50) and w.shape == row.shape and np.all(w > 0)
    assert np.isfinite(x).all() and np.isfinite(w).all()
    dirs = np.load(d.data / "directions.npz")["directions"]
    args = [torch.as_tensor(z, device=device) for z in (x, y, dirs)]
    if np.all(w == w[0]):
        distance = equal_sw2(*args)
    else:
        distance = sw2(args[0], torch.as_tensor(w, device=device), *args[1:])
    del args
    meta = dict(seed=d.seed, day=day, method=method)
    summary = dict(**meta, sw2=distance, count=float(w.sum()), true_count=len(y))
    keep = d.shared[row]
    x, row, w = x[keep], row[keep], w[keep]
    group = np.searchsorted(d.ids, d.a[row])
    n = np.array([(target["barcode"] == c).sum() for c in d.ids])
    pred = np.bincount(group, weights=w, minlength=len(n))
    seen = n > 0
    assert np.all(pred[seen] > 0)
    keep = seen[group]
    row, x, w, group = row[keep], x[keep], w[keep], group[keep]
    types, codes = np.unique(target["cell_types"], return_inverse=True)
    start_types, s_codes = np.unique(start["cell_types"], return_inverse=True)
    probs = type_probabilities(x, y, codes, device)
    if votes is not None:
        # Integer ballots avoid changing top-1 ties when pooling tips into a source.
        assert day == 6 and seen.all() and np.all(w == w[0])
        np.add.at(votes, row, np.rint(15 * probs).astype(np.int64))
    weighted = probs * (w / pred[group])[:, None]
    p = np.zeros((len(n), len(types)))
    q = np.zeros_like(p)
    np.add.at(q, group, weighted)
    joint = np.zeros((len(start_types), len(types)))
    np.add.at(joint, s_codes[row], weighted * (n[group] / n.sum())[:, None])
    details = []
    for i, c in enumerate(d.ids):
        record = dict(
            **meta, clone=int(c), n_obs=int(n[i]), n_pred=float(pred[i]), w2sq=None, js=None
        )
        if seen[i]:
            actual = target["barcode"] == c
            p[i] = np.bincount(codes[actual], minlength=len(types)) / n[i]
            take = group == i
            cost = cdist(x[take], y[actual], "sqeuclidean")
            value, info = ot.emd2(
                w[take] / w[take].sum(), [], cost, numItermax=10_000_000, log=True
            )
            if info["warning"]:
                raise ArithmeticError(info["warning"])
            record.update(js=js(p[i], q[i]), w2sq=float(value))
        details.append(record)
    np.testing.assert_allclose(q[seen].sum(1), 1, atol=1e-9)
    if families is not None and day == 6:
        assert seen.all() and reps is not None
        families.extend(family_hits(d, row, reps, probs.argmax(1), types, p, n))
    obs = n / n.sum()
    share = pred / pred.sum()
    av = lambda key: sum(obs[i] * record[key] for i, record in enumerate(details) if seen[i])
    summary.update(
        w2=float(np.sqrt(av("w2sq"))),
        js=float(av("js")),
        mae=float(obs @ abs(n - pred)),
        clone_count=float(pred.sum()),
        true_clone_count=int(n.sum()),
        share_js=js(obs, share),
        tv=float(0.5 * abs(share - obs).sum()),
        **lineage(p[seen], q[seen], n[seen], types, start_types, joint),
    )
    return (
        summary,
        details,
        dict(ids=d.ids[seen], n_obs=n[seen], types=types, truth=p[seen], prediction=q[seen]),
    )


def family_hits(d, row, reps, calls, types, truth, n):
    """Count D6 hits within a single simulated tree, never across replicas."""

    outcome = []
    for c, p, observed in zip(d.ids, truth, n):
        valid = (p > 0) & (types != "Undifferentiated")
        if valid.sum() < 2:
            continue
        sources = np.flatnonzero(d.a == c)
        use = d.a[row] == c
        trees = np.searchsorted(sources, row[use]) * N + reps[use]
        counts = np.zeros((N * len(sources), len(types)), np.int64)
        np.add.at(counts, (trees, calls[use]), 1)
        total = counts.sum(1)
        eligible = total >= 2
        mature = counts[:, valid]
        hit = (mature > 0).sum(1) >= 2
        pairs = mature.sum(1) ** 2 - (mature**2).sum(1)
        prob = pairs[eligible] / (total[eligible] * (total[eligible] - 1))
        outcome.append(
            dict(
                seed=d.seed,
                clone=int(c),
                n_obs=int(observed),
                trees=len(total),
                eligible=int(eligible.sum()),
                hits=int(hit.sum()),
                pair_sum=float(prob.sum()),
            )
        )
    return outcome


# Export per-cell and per-clone readouts for the branching SDE.
def result_files(variant):
    files = {
        "scores.csv",
        "clones.csv",
        "events.json",
        "families.csv",
        "shared_cells.npz",
        "scores_4.csv",
        "scores_6.csv",
        "clones_4.csv",
        "clones_6.csv",
        "fates_4.npz",
        "fates_6.npz",
    }
    return files | {"all_cells.npz"} if variant.use_z else files


def normalize(x):
    den = x.sum(1, keepdims=True)
    return np.divide(x, den, out=np.full(x.shape, np.nan), where=den > 0)


def distances(p, q):
    mid = (p + q) / 2
    tv = 0.5 * abs(p - q).sum(1)
    js = 0.5 * (rel_entr(p, mid) + rel_entr(q, mid)).sum(1)
    return tv, js, p.argmax(1) == q.argmax(1)


def _shared(d, soft, votes, fates, clones, stats, out):
    rows = np.flatnonzero(d.shared)
    plan = d.p[rows] @ soft
    ballots = votes[rows]
    g = plan.sum(1)
    p, q = normalize(plan), normalize(ballots)
    tv, js, top = distances(p, q)
    eligible = g > 0
    sampled = ballots.sum(1) > 0
    valid = eligible & sampled
    missed = int((eligible & ~sampled).sum())
    stats.update(
        cell_n=int(valid.sum()),
        cell_positive=int(eligible.sum()),
        cell_coverage=valid.sum() / eligible.sum(),
        cell_mass_coverage=g[valid].sum() / g.sum(),
        cell_tv=tv[valid].mean(),
        cell_top1=top[valid].mean(),
        cell_tv_penalized=(tv[valid].sum() + missed) / eligible.sum(),
        cell_newly_sampled=int((~eligible & sampled).sum()),
        cell_missing=missed,
        cell_js=js[valid].mean(),
    )
    np.savez_compressed(
        out / "shared_cells.npz",
        row=rows,
        barcode=d.a[rows],
        G=g,
        descendants=ballots.sum(1) // 15,
        types=fates["types"],
        coupling=p,
        flow=q,
        tv=tv,
    )
    groups = np.searchsorted(d.ids, d.a[rows])
    mass, tips = np.zeros_like(fates["truth"]), np.zeros_like(fates["truth"])
    np.add.at(mass, groups, plan)
    np.add.at(tips, groups, ballots)
    n = fates["n_obs"]
    np.testing.assert_allclose(mass.sum(1), n, atol=1e-8, rtol=0)
    p, q = normalize(mass), normalize(tips)
    np.testing.assert_allclose(q, fates["prediction"], atol=1e-10, rtol=0)
    fates.update(coupling=p, prediction=q)
    tv, js, top = distances(p, q)
    clones["coupling_tv"] = tv
    clones["coupling_top1"] = top.astype(float)
    stats.update(
        coupling_tv=np.average(tv, weights=n),
        coupling_top1=np.average(top, weights=n),
        coupling_tv_penalized=np.average(tv, weights=n),
        coupling_top1_penalized=np.average(top, weights=n),
        coupling_js=np.average(js, weights=n),
    )


def _all(d, soft, votes, types, stats, out):
    valid = votes.sum(1) > 0
    g = d.g[valid]
    assert (g > 0).all() and votes.sum() == int(stats["count"] * N * 15)
    p, q = normalize(d.p[valid] @ soft), normalize(votes[valid])
    np.savez_compressed(
        out / "all_cells.npz",
        row=np.flatnonzero(valid),
        G=g,
        votes=votes[valid],
        coupling=p,
        flow=q,
        types=types,
    )
    for name, values in zip(("tv", "js", "top1"), distances(p, q)):
        stats[f"all_cell_{name}"] = values.mean()
        stats[f"all_g_{name}"] = np.average(values, weights=g)
    stats.update(
        all_g_coverage=g.sum() / d.g.sum(),
        all_cell_n=int(valid.sum()),
        all_cell_positive=int((d.g > 0).sum()),
    )


@torch.no_grad()
def assess(d, day, x, row, rep, device, out, variant):
    """Score every tip. Estimate source-level alignment only at the endpoint."""
    trees, votes = [], None
    if day == 6:
        target = snapshots(d.data, [6])[0]
        types, codes = np.unique(target["cell_types"], return_inverse=True)
        votes = np.zeros((len(d.a), len(types)), dtype=np.int64)
    method = "5x256_z" if variant.use_z else "5x256_no_z"
    stats, records, fates = evaluate(
        d,
        day,
        x,
        row,
        np.full(len(row), 1 / N),
        device,
        method,
        families=trees if day == 6 else None,
        reps=rep[d.shared[row]] if day == 6 else None,
        votes=votes,
    )
    clones = pd.DataFrame(records)
    detected = clones.n_obs > 0
    fates["n_pred"] = clones.loc[detected, "n_pred"].to_numpy()
    covered = detected & (clones.n_pred > 0)
    stats.update(
        n_observed=int(detected.sum()),
        n_covered=int(covered.sum()),
        clone_coverage=covered.sum() / detected.sum(),
        weight_coverage=clones.loc[covered, "n_obs"].sum() / clones.n_obs.sum(),
        js_penalized=np.average(np.where(covered, clones.js, np.log(2)), weights=clones.n_obs),
        detected=clones.loc[detected, "n_pred"].sum(),
        undetected=clones.loc[~detected, "n_pred"].sum(),
    )
    if day == 6:
        reference = target["points"]
        soft = type_probabilities(reference, reference, codes, "cpu")
        _shared(d, soft, votes, fates, clones, stats, out)
        families = pd.DataFrame(trees)
        assert len(families) == 25 and (families.eligible > 0).all()
        families.to_csv(out / "families.csv", index=False)
        stats.update(
            weighted_hit=np.average(families.hits / families.eligible, weights=families.n_obs),
            hits=families.hits.sum(),
            eligible=families.eligible.sum(),
        )
        if variant.use_z:
            # Bound working memory for the additional all-source diagnostic.
            for batch in range(0, len(row), 32768):
                block = slice(batch, batch + 32768)
                keep = ~d.shared[row[block]]
                if keep.any():
                    probs = type_probabilities(x[block][keep], reference, codes, device)
                    np.add.at(votes, row[block][keep], np.rint(15 * probs).astype(np.int64))
            _all(d, soft, votes, types, stats, out)
    np.savez_compressed(out / f"fates_{day}.npz", **fates)
    clones.to_csv(out / f"clones_{day}.csv", index=False)
    pd.DataFrame([stats]).to_csv(out / f"scores_{day}.csv", index=False)
    return stats
