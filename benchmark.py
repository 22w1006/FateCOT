"""Audit selected LARRY source-G forecasts. Use --all to compare both z settings."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import rel_entr

from metrics import result_files
from model import step_ratios
from predict import add_variants, fingerprint, selected_variants
from train import verify
from utils import (
    ROOT,
    SEEDS,
    STEPS,
    Endpoints,
    N,
    add_mmd,
    prediction_dir,
    run_root,
    setup,
    sha,
    write_json,
)

METRICS = [
    "sw2",
    "w2",
    "js",
    "mae",
    "tv",
    "share_js",
    "count",
    "clone_count",
    "min_cross",
    "pred_unresolved",
    "cross_conditional",
    "coverage",
    "detected",
    "undetected",
]
DAYS = {4: (14325, 634, 290), 6: (10285, 1991, 422)}


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def same(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-9)


def validate_one(d, v, folder, weights):
    meta = json.loads((folder / "complete.json").read_text())
    assert meta["signature"] == fingerprint(d, weights, v)
    assert set(meta["results"]) == result_files(v)
    for f, h in meta["results"].items():
        assert sha(folder / f) == h, f"Changed result {folder/f}"
    s, c, f = [read(folder / name) for name in ("scores.csv", "clones.csv", "families.csv")]
    assert (len(s), len(c), len(f)) == (2, 844, 25)
    assert set(s.seed) == set(c.seed) == set(f.seed) == {d.seed}
    assert set(s.method) == set(c.method) == {v.name}
    assert set(s.day) == set(c.day) == {4, 6}
    assert not f.clone.duplicated().any() and f.n_obs.sum() == 289 and f.trees.sum() == 41 * N
    assert ((f.hits <= f.eligible) & (f.eligible <= f.trees)).all()
    for day, (total, count, used) in DAYS.items():
        sub = c[c.day == day].sort_values("clone")
        row = s[s.day == day].iloc[0]
        np.testing.assert_array_equal(sub.clone, d.ids)
        n, y = sub.n_obs.to_numpy(), sub.n_pred.to_numpy()
        obs = n > 0
        w = n / n.sum()
        q = y / y.sum()
        assert (n.sum(), obs.sum(), row.true_count, row.true_clone_count) == (
            count,
            used,
            total,
            count,
        )
        assert np.isfinite(y).all() and (y >= 0).all() and (y[obs] > 0).all()
        a = sub.loc[obs, "js"].to_numpy()
        b = sub.loc[obs, "w2sq"].to_numpy()
        same(
            [np.sqrt(w[obs] @ b), w[obs] @ a, w @ abs(n - y), abs(w - q).sum() / 2, y.sum()],
            [row.w2, row.js, row.mae, row.tv, row.clone_count],
        )
        s.loc[s.day == day, "detected"] = y[obs].sum()
        s.loc[s.day == day, "undetected"] = y[~obs].sum()
        with np.load(folder / f"fates_{day}.npz") as z:
            np.testing.assert_array_equal(z["ids"], d.ids[obs])
            np.testing.assert_array_equal(z["n_obs"], n[obs])
            p1, p2 = z["truth"], z["prediction"]
            mean = (p1 + p2) / 2
            same(p2.sum(1), 1.0)
            same((rel_entr(p1, mean) + rel_entr(p2, mean)).sum(1) / 2, a)
    events = json.loads((folder / "events.json").read_text())
    assert events["method"] == v.name and events["seed"] == d.seed
    assert len(events["free"]) == len(events["shared"]) == N // 32
    rows = events["shared"] + events["free"]
    for data, initial, metric in [
        (rows, len(d.g), "count"),
        (events["shared"], int(d.shared.sum()), "clone_count"),
    ]:
        same(
            initial + sum(r["birth"] - r["loss"] for r in data) / N,
            s.loc[s.day == 6, metric].item(),
        )
    audit = {
        k: sum(r[k] for r in rows)
        for k in ("birth", "loss", "switches", "parent_steps", "above_two", "below_zero")
    }
    audit.update(
        method=v.name,
        seed=d.seed,
        max_r=max(r["max_r"] for r in rows),
        min_r=min(r["min_r"] for r in rows),
    )
    if not v.use_z:
        assert audit["switches"] == 0
    return s, c, f.assign(method=v.name), audit


def expected(d):
    """Per-tree variance recursion for fixed G. Average N independent trees per source."""
    ratios = step_ratios(torch.from_numpy(d.g)).clamp(0, 2).numpy()
    mass, variance = np.ones_like(d.g), np.zeros_like(d.g)
    for k, mean in enumerate(ratios, start=1):
        p = np.abs(mean - 1)
        variance = mean**2 * variance + mass * p * (1 - p)
        mass = mass * mean
        if k not in (STEPS // 2, STEPS):
            continue
        day = 4 if k == STEPS // 2 else 6
        same(mass, np.where(d.g > 0, d.g ** (k / STEPS), 1 - k / STEPS))
        yield dict(
            seed=d.seed,
            day=day,
            law="exp",
            count=mass.sum(),
            clone_count=mass[d.shared].sum(),
            mc_sd=np.sqrt(variance.sum() / N),
            clone_mc_sd=np.sqrt(variance[d.shared].sum() / N),
        )


def stat_family(f):
    t = f.groupby(["method", "clone"], sort=False).agg(
        dict(n_obs="first", trees="sum", eligible="sum", hits="sum")
    )
    result = []
    for name, g in t.groupby(level="method", sort=False):
        assert len(g) == 25 and g.n_obs.sum() == 289 and (g.eligible > 0).all()
        result.append(
            dict(
                method=name,
                weighted_hit=np.average(g.hits / g.eligible, weights=g.n_obs),
                hits=g.hits.sum(),
                eligible=g.eligible.sum(),
                trees=g.trees.sum(),
                hit_clones=(g.hits > 0).sum(),
            )
        )
    return pd.DataFrame(result)


def count_groups(d, clones):
    """Diagnose D4 detection and D6 endpoint-growth errors using observations only."""
    a = np.array([(d.a == i).sum() for i in d.ids])
    b = np.array([(d.b == i).sum() for i in d.ids])
    panels = []
    for (method, seed), cells in clones.groupby(["method", "seed"]):
        panel = dict(method=method, seed=seed)
        mid = cells[cells.day == 4].sort_values("clone")
        end = cells[cells.day == 6].sort_values("clone")
        np.testing.assert_array_equal(end.clone, d.ids)
        np.testing.assert_array_equal(end.n_obs, b)
        panel["d4_seen"] = mid.loc[mid.n_obs > 0, "n_pred"].sum()
        panel["d4_unseen"] = mid.loc[mid.n_obs == 0, "n_pred"].sum()
        for group, mask, target in [
            ("d6_low", b <= a, 181),
            ("d6_mid", (b > a) & (b < 4 * a), 354),
            ("d6_high", b >= 4 * a, 1456),
        ]:
            assert b[mask].sum() == target
            panel[group] = end.n_pred.to_numpy()[mask].sum()
        panels.append(panel)
    return pd.DataFrame(panels)


def paired(clones, scores, pairs):
    """Resample 422 clones jointly across both arms and seeds, separately for each day."""
    out = []
    methods = list(dict.fromkeys(m for p in pairs for m in p))
    for day in DAYS:
        g = clones[(clones.day == day) & clones.method.isin(methods)]
        idx = pd.MultiIndex.from_product([methods, SEEDS])
        fields = []
        for col in ("n_pred", "w2sq", "js"):
            x = g.pivot(index=["method", "seed"], columns="clone", values=col).reindex(idx)
            fields.append(x.fillna(0).to_numpy().reshape(len(methods), 3, 422))
        pred, w2, js = fields
        n = g.groupby("clone").n_obs.first().to_numpy()

        def stats(ix):
            measured = n[ix]
            v = pred[..., ix]
            q = measured / measured.sum(axis=-1, keepdims=True)
            p = v / v.sum(axis=-1, keepdims=True)
            return np.stack(
                [
                    np.sqrt((q * w2[..., ix]).sum(-1)),
                    (q * js[..., ix]).sum(-1),
                    (q * abs(v - measured)).sum(-1),
                    0.5 * abs(p - q).sum(-1),
                ],
                axis=-1,
            )

        observed = stats(np.arange(len(n)))
        cols = ["w2", "js", "mae", "tv"]
        against = scores[scores.day == day].set_index(["method", "seed"]).reindex(idx)
        same(observed.reshape(-1, 4), against[cols])
        rng = np.random.default_rng((20261215, day))
        batches = [stats(rng.integers(422, size=(64, 422))).mean(axis=1) for _ in range(156)]
        batches.append(stats(rng.integers(422, size=(16, 422))).mean(axis=1))
        boot = np.concatenate(batches, axis=1)
        assert boot.shape == (len(methods), 10000, 4)
        for ref, m in pairs:
            i, j = methods.index(ref), methods.index(m)
            diff = observed[j] - observed[i]
            lo, hi = np.quantile(boot[j] - boot[i], [0.025, 0.975], axis=0)
            for c, col in enumerate(cols):
                out.append(
                    dict(
                        day=day,
                        reference=ref,
                        method=m,
                        metric=col,
                        delta=diff[:, c].mean(),
                        lo=lo[c],
                        hi=hi[c],
                        better_seeds=(diff[:, c] < -1e-10).sum(),
                    )
                )
    return pd.DataFrame(out)


def run(args):
    setup("cpu")
    rows, clones, trees, audits, analytic = [], [], [], [], []
    for seed in SEEDS:
        weights = args.checkpoints / f"seed{seed}"
        if args.preview and not (weights / "trained.json").exists():
            continue
        d = Endpoints(args.data, seed, mmd=args.mmd)
        verify(d, weights)
        if not args.preview:
            analytic.extend(expected(d))
        for v in args.variants:
            folder = args.results / v.name / f"seed{seed}"
            if not (folder / "complete.json").exists():
                if args.preview:
                    continue
                flag = "--z" if v.use_z else "--no-z"
                raise FileNotFoundError(
                    f"Missing prediction in {folder}. Run predict.py --mmd {args.mmd} {flag} "
                    "with matching data, checkpoints and output directory first."
                )
            s, c, t, a = validate_one(d, v, folder, weights)
            rows.append(s)
            clones.append(c)
            trees.append(t)
            audits.append(a)
    if not rows:
        print("No simulations completed yet")
        return
    s, c, t = [pd.concat(xs, ignore_index=True) for xs in (rows, clones, trees)]
    ids = ["method", "day"]
    av = s.groupby(ids, sort=False)[METRICS].mean().reset_index()
    print(s.groupby("method").seed.nunique().to_string())
    print(
        av[["method", "day", "sw2", "w2", "js", "tv", "mae", "clone_count"]]
        .round(5)
        .to_string(index=False)
    )
    if args.preview:
        return
    assert len(audits) == len(SEEDS) * len(args.variants)
    assert (len(s), len(c), len(t)) == (2 * len(audits), 844 * len(audits), 25 * len(audits))
    assert np.isfinite(s[METRICS]).all().all()
    # The two velocity models share the exact same source-wise birth and death draws.
    names = [v.name for v in args.variants]
    if {"source_exp_z", "source_exp_no_z"} <= set(names):
        a, b = [
            c[c.method == method].sort_values(["seed", "day", "clone"])
            for method in ("source_exp_z", "source_exp_no_z")
        ]
        np.testing.assert_array_equal(a.n_pred, b.n_pred)
        pop = s.pivot(index=["seed", "day"], columns="method", values="count")
        np.testing.assert_array_equal(pop.source_exp_z, pop.source_exp_no_z)
    expected_counts = pd.DataFrame(analytic)
    ss = read(args.static_scores)
    assert len(ss) == 9 and set(ss.phase) == {"fixed"} and set(ss.method) == {"count"}
    cp = ss[ss.stage == "CP"].sort_values(["seed", "day"])
    np.testing.assert_array_equal(expected_counts[["seed", "day"]], cp[["seed", "day"]])
    same(expected_counts[["count", "clone_count"]], cp[["count", "clone_count"]])
    family = stat_family(t)
    assert (family.trees == 15744).all()
    pairs = [("source_exp_no_z", "source_exp_z")] if len(args.variants) == 2 else []
    ci = paired(c, s, pairs) if pairs else None
    for ref, name in pairs:
        for day in DAYS:
            for metric in ("sw2", "min_cross", "cross_conditional"):
                wide = s[s.day == day].pivot(index="seed", columns="method", values=metric)
                diff = wide[name] - wide[ref]
                ci.loc[len(ci)] = dict(
                    reference=ref,
                    method=name,
                    day=day,
                    metric=metric,
                    delta=diff.mean(),
                    better_seeds=int((diff < -1e-10).sum()),
                    lo=np.nan,
                    hi=np.nan,
                )
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    frames = dict(
        scores=s,
        means=av,
        std=s.groupby(ids, sort=False)[METRICS].std().reset_index(),
        families=family,
        tree_counts=t,
        clones=c,
        groups=count_groups(d, c),
        events=pd.DataFrame(audits),
        expected=expected_counts,
    )
    if pairs:
        frames["paired"] = ci
    for name, frame in frames.items():
        frame.to_csv(out / (name + ".csv"), index=False)
    log = dict(
        models=names,
        seeds=list(SEEDS),
        simulations=len(audits),
        forecasts=len(s),
        clone_rows=len(c),
        trees_per_model=int(family.trees.iat[0]),
        paired_bootstrap=10000 if pairs else 0,
        parent_steps=sum(a["parent_steps"] for a in audits),
        maximum_ratio=max(a["max_r"] for a in audits),
        clipped=sum(a["above_two"] + a["below_zero"] for a in audits),
    )
    write_json(out / "checks.json", log)
    print(log)
    print("Saved", out)


def parse_args(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    add_mmd(cli)
    add_variants(cli)
    cli.add_argument("--data", type=Path)
    cli.add_argument("--checkpoints", type=Path)
    cli.add_argument("--results", type=Path)
    cli.add_argument("--static-scores", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument(
        "--preview", action="store_true", help="Audit only completed jobs. Do not write tables."
    )
    args = cli.parse_args(argv)
    args.variants = selected_variants(args)
    root = run_root(args.mmd)
    args.data = args.data or root / "data"
    args.checkpoints = args.checkpoints or root / "checkpoints"
    args.results = args.results or prediction_dir(args.mmd)
    args.static_scores = args.static_scores or root / "data" / "static_scores.csv"
    label = "both" if len(args.variants) == 2 else args.variants[0].name
    args.out = args.out or ROOT / "outputs" / f"x{args.mmd}" / "benchmark" / label
    return args


if __name__ == "__main__":
    run(parse_args())
