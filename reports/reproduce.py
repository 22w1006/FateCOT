"""Audit the LARRY snapshot and rebuild the publication tables under build/."""

import numpy as np
import pandas as pd
from scipy.special import rel_entr
from scipy.stats import spearmanr

from benchmark import paired, read, same, stat_family, validate_one
from metrics import type_probabilities
from model import Variant
from train import verify
from utils import Endpoints, prediction_dir, setup, snapshots

from .render import (
    ARMS,
    BASELINES,
    BUILD,
    INPUT,
    KEY,
    LINEAGE,
    ODE,
    ROOT,
    SCORE,
    SDE,
    SEEDS,
    TABLES,
    refresh,
)


def normalize(values):
    total = values.sum(axis=1, keepdims=True)
    return np.divide(values, total, out=np.full_like(values, np.nan), where=total > 0)


def tv(x, y):
    return 0.5 * np.abs(x - y).sum(axis=1)


def alignment():
    """Use the same set of finite origins for every method within each seed.

    For the five controls the archive holds P @ soft_label restricted to shared
    rows. This is sufficient for TV and argmax and avoids dense transport plans.
    Clone probabilities are aggregated using the original unnormalized votes.
    """
    target = snapshots(ROOT / "data", [6])[0]
    types, codes = np.unique(target["cell_types"], return_inverse=True)
    soft = type_probabilities(target["points"], target["points"], codes, "cpu")
    records = []
    with np.load(INPUT / "d6_plan_votes.npz") as plans, np.load(INPUT / "d6_controls.npz") as flows:
        for file in (plans, flows):
            np.testing.assert_array_equal(types, file["types"])
        for seed in SEEDS:
            d = Endpoints(ROOT / "data", seed, 4)
            src = np.flatnonzero(d.shared)
            for file in (plans, flows):
                np.testing.assert_array_equal(src, file["source"])
            groups = np.searchsorted(d.ids, d.a[src])
            counts = np.array([(d.b == cid).sum() for cid in d.ids])

            def pool(votes):
                agg = np.zeros((len(d.ids), len(types)))
                np.add.at(agg, groups, votes)
                return normalize(agg)

            common = np.ones(len(src), dtype=bool)
            pairs = {}
            ours = d.p[src] @ soft
            for name in ARMS:
                if name in ODE or name in SDE:
                    votes = ours
                else:
                    key = str(seed) if name == "mmd" else "fixed"
                    votes = plans[f"{name}_{key}"]
                prior = normalize(votes)
                if name in SDE:
                    path = prediction_dir(4) / SDE[name] / f"seed{seed}" / "shared_cells.npz"
                    with np.load(path) as z:
                        np.testing.assert_array_equal(src, z["row"])
                        np.testing.assert_allclose(prior, z["coupling"], atol=1e-10, rtol=0)
                        mass, flow = z["descendants"], z["flow"]
                else:
                    mass = d.g[src] if name in ODE else np.ones(len(src))
                    flow = flows[f"{name}_{seed}"]
                valid = np.isfinite(flow).all(axis=1)
                np.testing.assert_array_equal(valid, mass > 0)
                np.testing.assert_allclose(flow[valid].sum(axis=1), 1, atol=1e-10, rtol=0)
                common &= np.isfinite(prior).all(axis=1) & valid
                pairs[name] = prior, flow, pool(votes), pool(np.nan_to_num(flow) * mass[:, None])
            for name, (p, q, cp, pred) in pairs.items():
                records.append(
                    dict(
                        method=name,
                        seed=seed,
                        n=common.sum(),
                        clone_tv=np.average(tv(cp, pred), weights=counts),
                        cell_tv=tv(p[common], q[common]).mean(),
                        top1=(p[common].argmax(axis=1) == q[common].argmax(axis=1)).mean(),
                    )
                )
    return pd.DataFrame(records)


def shared_truth():
    cells = snapshots(ROOT / "data", (2, 4, 6))
    first, _, last = [d["barcode"] for d in cells]
    ids = np.intersect1d(first[first >= 0], last)
    truth = {
        day: np.array([(s["barcode"] == c).sum() for c in ids]) for day, s in zip((2, 4, 6), cells)
    }
    assert len(ids) == 422 and [n.sum() for n in truth.values()] == [579, 634, 1991]
    return ids, truth


def rho(a, b):
    a, b = np.round(a, 12), np.round(b, 12)
    return np.nan if np.ptp(a) == 0 or np.ptp(b) == 0 else spearmanr(a, b).statistic


def check_scores(scores, clones, static=False):
    """Recompute each clone metric; population SW2 and lineage scores require the original clouds."""
    key = KEY + (["stage"] if static else [])
    ids, truth = shared_truth()
    a = truth[2] / truth[2].sum()
    tab = scores.set_index(key, verify_integrity=True).copy()
    groups = clones.groupby(key, sort=False)
    assert set(tab.index) == set(groups.groups)
    for index, g in groups:
        g = g.sort_values("clone")
        n, v = g.n_obs.to_numpy(), g.n_pred.to_numpy()
        np.testing.assert_array_equal(g.clone, ids)
        np.testing.assert_array_equal(n, truth[index[2]])
        seen = n > 0
        assert np.isfinite(v).all() and (v >= 0).all() and (v[seen] > 0).all()
        p, q = n / n.sum(), v / v.sum()
        w = p[seen]
        vals = dict(
            w2=np.sqrt(w @ g.w2sq.to_numpy()[seen]),
            js=w @ g.js.to_numpy()[seen],
            mae=p @ abs(n - v),
            tv=abs(p - q).sum() / 2,
            clone_count=v.sum(),
            share_js=0.5 * (rel_entr(p, (p + q) / 2) + rel_entr(q, (p + q) / 2)).sum(),
        )
        if static and index[-1] == "coupling":
            vals.update(
                same_barcode=w @ g.same_barcode.to_numpy(),
                type_support=w @ g.type_support.to_numpy(),
            )
        for name, value in vals.items():
            same(value, tab.at[index, name])
        tab.loc[index, ["obs_count", "unseen_count", "rho", "change_rho"]] = [
            v[seen].sum(),
            v[~seen].sum(),
            rho(q, p),
            rho(q - a, p - a),
        ]
    return tab.reset_index()


def static_inputs():
    saved = read(INPUT / "static.csv")
    # External couplings are fixed. COT-MMD and FateCOT4 refit the three stages per seed.
    stages = 3
    expected = {m: stages * (len(SEEDS) if m == "mmd" else 1) for m in BASELINES}
    assert saved.groupby("method").size().to_dict() == expected
    ours = read(ROOT / "data" / "static_scores.csv").assign(method="fc4")
    scores = pd.concat([saved, ours[saved.columns]], ignore_index=True)
    clones = pd.concat(
        [read(INPUT / "static_clones.csv.gz"), read(INPUT / "fc4_static_clones.csv.gz")],
        ignore_index=True,
    )
    scores.seed, clones.seed = scores.seed.astype(str), clones.seed.astype(str)
    assert len(scores) == sum(expected.values()) + stages * len(SEEDS)
    assert len(clones) == len(scores) * 422
    return check_scores(scores, clones, True)


def collect():
    scores = [read(INPUT / "controls_scores.csv.gz")]
    clones = [read(INPUT / "controls_clones.csv.gz")]
    families = []
    for seed in SEEDS:
        d = Endpoints(ROOT / "data", seed, 4)
        weights = ROOT / "checkpoints" / f"seed{seed}"
        verify(d, weights)
        for name, path in SDE.items():
            v = Variant(name == "fc4")
            folder = prediction_dir(4) / path / f"seed{seed}"
            s, c, f, _ = validate_one(d, v, folder, weights)
            scores.append(s.assign(method=name))
            clones.append(c.assign(method=name))
            families.append(f.assign(method=name))
    detail = KEY + ["clone", "n_obs", "n_pred", "w2sq", "js"]
    s = pd.concat([v[KEY + SCORE + LINEAGE] for v in scores], ignore_index=True)
    c = pd.concat([v[detail] for v in clones], ignore_index=True)
    s = s.sort_values(["seed", "method", "day"], key=ordered).reset_index(drop=True)
    c = c.sort_values(["seed", "method", "day", "clone"], key=ordered).reset_index(drop=True)
    assert len(s) == 54 and len(c) == 22788 and set(s.method) == set(ARMS)
    assert s.groupby(["method", "day"]).seed.nunique().eq(3).all()
    s = check_scores(s, c)
    f = pd.concat(families, ignore_index=True)
    for df, extra, cols in [
        (s, ["day"], ["count", "clone_count", "mae", "tv"]),
        (c, ["day", "clone"], ["n_pred"]),
        (f, ["clone"], ["eligible", "trees"]),
    ]:
        for pos, neg in [("fc4", "x4_no_z"), ("fc4_ode", "fc4_ode_no_z")]:

            def subset(m):
                return df[df.method == m].sort_values(["seed", *extra])[cols]

            same(subset(pos), subset(neg))
    return s, c, f


def ordered(column):
    if column.name == "method":
        return column.map({method: i for i, method in enumerate(ARMS)})
    return column


def aggregate(frame, keys):
    cols = [k for k in frame.select_dtypes("number") if k not in keys + ["seed", "t"]]
    values = frame.groupby(keys, sort=False)[cols].agg(["mean", "std", "count"])
    values.columns = [f"{field}_{kind}" for field, kind in values.columns]
    return values.reset_index()


def run():
    setup("cpu")
    dest = BUILD / "tables"
    dest.mkdir(parents=True, exist_ok=True)
    static = static_inputs()
    s, c, f = collect()
    trees = stat_family(f)
    for num in (1438, 3400):
        g = f[f.clone == num].groupby("method")[["eligible", "hits"]].sum()
        trees[f"hit_{num}"] = trees.method.map(g.hits / g.eligible)
    pairs = [(ref, m) for ref in BASELINES for m in [*SDE, *ODE]]
    pairs += [
        ("fc4_ode", "fc4"),
        ("fc4_ode_no_z", "x4_no_z"),
        ("x4_no_z", "fc4"),
        ("fc4_ode_no_z", "fc4_ode"),
    ]
    results = dict(
        static=static,
        static_summary=aggregate(static, ["method", "stage", "day"]),
        trajectory=s,
        trajectory_summary=aggregate(s, ["method", "day"]),
        paired=paired(c, s, pairs),
        tree_clones=f,
        families=trees,
        alignment=alignment(),
    )
    prev = read(INPUT / "capacity_reference.csv")
    prev = prev[prev.method.isin(ARMS)]
    values = ["sw2", "w2", "js", "count", "clone_count", "mae", "tv"]
    diff = s[KEY + values].merge(
        prev[KEY + values], on=KEY, suffixes=("_wide", "_small"), validate="one_to_one"
    )
    assert len(diff) == len(s)
    for key in values:
        diff[key] = diff[key + "_wide"] - diff[key + "_small"]
    same(diff[["count", "clone_count", "mae", "tv"]], 0)
    results["capacity_change"] = diff
    results["trajectory_clones"] = c
    for key, frame in results.items():
        name = key + (".csv.gz" if key == "trajectory_clones" else ".csv")
        published = read(TABLES / name)
        pd.testing.assert_frame_equal(
            frame, published, check_dtype=False, check_exact=False, atol=1e-10, rtol=1e-10
        )
        # Keep full precision for plots and a stable gzip timestamp for the clone table.
        compression = {"method": "gzip", "mtime": 0} if name.endswith(".gz") else None
        frame.to_csv(dest / name, index=False, compression=compression)
    print(f"Verified {len(results)} CSVs, {len(s)} trajectory rows and {len(c)} clone rows")
    refresh(dest)


if __name__ == "__main__":
    run()
