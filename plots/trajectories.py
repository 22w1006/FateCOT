"""Projected ODE paths, SDE densities and individual simulated families.

The six examples use seed 17. Coordinate projections are for display only.
The W₂ labels use 50 PCs and the family hit rates pool all three seeds.
"""

import matplotlib
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from scipy.ndimage import gaussian_filter

from .style import (
    BASELINES,
    CASES,
    D4,
    D6,
    DARK,
    DATA,
    INK,
    SDE,
    SUB,
    TABLES,
    main_arm,
    names as get_names,
    plt,
    read,
    save,
    tr,
)

LIMIT = 0.01  # Drawing threshold only. W₂ uses all paths.


def occupancy(xy, counts, lo, hi):
    """Each time contributes 1/T, shared equally by its living descendants."""
    sizes = counts.sum(axis=1)
    assert np.all(sizes > 0) and sizes.sum() == len(xy)
    weights = np.repeat(1.0 / (len(sizes) * sizes), sizes)
    grid = np.histogram2d(
        *xy.T, bins=(242, 170), range=np.stack([lo, hi], axis=1), weights=weights
    )[0].T
    np.testing.assert_allclose(grid.sum(), 1, atol=1e-10, rtol=0)
    return gaussian_filter(grid, sigma=1.85)


def marks(ax, xy, days):
    for day, marker, col, area in [(4, "x", D4, 40), (6, "o", D6, 42), (2, "o", DARK, 49)]:
        p = xy[days == day]
        kw = (
            dict(color=col)
            if day == 4
            else dict(
                facecolors="none" if day == 6 else col, edgecolors=col if day == 6 else "white"
            )
        )
        ax.scatter(
            *p.T,
            marker=marker,
            s=area,
            linewidths=1.65 if day == 4 else 1.25,
            zorder=6 if day == 2 else 5,
            **kw,
        )


def traces(ax, paths, prob):
    for xy, p in zip(paths, prob):
        strength = p**0.5
        ax.plot(*xy.T, color=INK, lw=0.55 + 1.65 * strength, alpha=0.39 + 0.61 * strength, zorder=2)
        for k, shape in [((len(xy) - 1) // 2, "o"), (-1, "^")]:
            ax.scatter(
                *xy[k],
                marker=shape,
                s=10 + 38 * strength,
                color=INK,
                edgecolor="white",
                linewidth=0.5,
                zorder=3,
            )


DENSITY = matplotlib.colors.LinearSegmentedColormap.from_list(
    "residence",
    [
        (1, 0.89, 0.63, 0),
        (0.99, 0.81, 0.42, 0.72),
        (0.96, 0.52, 0.14, 0.95),
        (0.74, 0.21, 0.07, 1),
        (0.43, 0.085, 0.03, 1),
    ],
)


def shade(relative):
    return np.log1p(110 * relative) / np.log(111)


def density_legend(fig):
    fig.text(
        0.52,
        0.885,
        tr("分支 SDE   ·   128 棵树的轨迹密度", "Branching SDE   ·   128 trees"),
        color=SUB,
        fontsize=12,
    )
    ax = fig.add_axes([0.702, 0.887, 0.16, 0.009])
    ax.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap=DENSITY, extent=[0, 1, 0, 1])
    ax.set_xticks(shade(np.array([0.01, 0.10, 1.0])), ["1%", "10%", "100%"])
    ax.set_yticks([])
    ax.tick_params(colors=SUB, labelsize=9, length=2, pad=2)
    ax.spines[:].set_visible(False)
    fig.text(0.88, 0.885, tr("相对同一行峰值", "Row peak"), color=SUB, fontsize=11)


def atlas_plot(cases, cloud, out, *, branching):
    """One camera per clone and one shared scale per pair of SDE panels."""
    ode_names = BASELINES | get_names("ODE")
    sde_names = BASELINES | get_names("SDE", short=True)
    names = sde_names if branching else ode_names
    arm_days = {main_arm(d, ode=not branching): d for d in (4, 6)}
    colors = {4: D4, 6: D6}
    title = (
        tr("五个基线与 FateCOT4 分支 SDE 轨迹密度", "Baselines and FateCOT4 branching SDE density")
        if branching
        else tr("单起点克隆的 ODE 轨迹", "ODE paths for single-origin clones")
    )
    footer = (
        tr(
            "左五列为基线 ODE 轨迹。右两列汇总 128 棵树的 50 个时刻，每个时刻等权。颜色越深，后代越常出现在该区域。同一行共用色阶。",
            "Baseline ODE paths on the left. SDE panels show occupancy across 128 trees at 50 equally weighted times. Both panels use the same density scale within each row.",
        )
        if branching
        else tr(
            "无 z 的 ODE 从每个起点生成一条轨迹。有 z 时仅画概率 ≥ 1% 的去向，评分包含全部去向。两种 ODE 均未模拟细胞分裂。",
            "One ODE path per origin without z. With z, only destinations with probability ≥ 1% are drawn, and all are scored. Neither ODE simulates cell division.",
        )
    )
    fig = plt.figure(figsize=(21.9, 16.9))
    fig.text(
        0.022,
        0.947,
        f"LARRY     /     5×256     /     {title}",
        fontsize=22,
        color=DARK,
        weight="bold",
    )
    fig.text(
        0.023,
        0.916,
        tr(
            "种子 17   ·   每行共用 SPRING 坐标。灰点为实测背景。图下为原始 50 维 W₂。FateCOT4 的 D4 插值用有 z，D6 端点遵循度用无 z。",
            "Seed 17. Gray points are observed cells in SPRING. W₂ uses the original 50 PCs. Primary comparisons use +z at D4 and −z at D6.",
        ),
        fontsize=13,
        color=SUB,
    )
    legend = [
        Line2D(
            [],
            [],
            marker=m,
            linestyle="",
            markersize=7,
            color=col,
            markerfacecolor="none" if col == D6 else col,
            markeredgewidth=1.6,
            label=name,
        )
        for m, col, name in [
            ("o", DARK, tr("实测 D2", "Observed D2")),
            ("x", D4, tr("实测 D4", "Observed D4")),
            ("o", D6, tr("实测 D6", "Observed D6")),
            ("o", INK, tr("ODE 预测 D4", "ODE D4") if branching else tr("预测 D4", "Predicted D4")),
            ("^", INK, tr("ODE 预测 D6", "ODE D6") if branching else tr("预测 D6", "Predicted D6")),
        ]
    ]
    fig.legend(
        handles=legend,
        loc="center left",
        bbox_to_anchor=(0.016, 0.89),
        ncol=5,
        frameon=False,
        fontsize=12,
        labelcolor=SUB,
        columnspacing=1.7,
    )
    if branching:
        density_legend(fig)
    else:
        note = tr(
            "右侧两列共用配对。最右列按去向分别积分，线宽随去向概率增加。",
            "Same coupling for both ODEs. Thicker lines indicate more probable destinations.",
        )
        fig.text(0.50, 0.884, note, color=SUB, fontsize=11.5)
    left, width, height = 0.099, 0.886 / len(names), 0.098
    fig.text(0.022, 0.852, tr("实测细胞数", "Observed count"), color=SUB, fontsize=11)
    for j, (m, name) in enumerate(names.items()):
        fig.text(
            left + (j + 0.5) * width,
            0.852,
            name,
            ha="center",
            fontsize=12.5,
            weight="bold",
            color=colors.get(arm_days.get(m), DARK),
        )
    for i, (clone, case) in enumerate(cases.items()):
        models, days = {key: case["models"][key] for key in names}, case["days"]
        block = np.vstack([case["real"]] + [v["xy"].reshape(-1, 2) for v in models.values()])
        center = (block.max(0) + block.min(0)) / 2
        inch = np.array([(width - 0.006) * fig.get_figwidth(), height * fig.get_figheight()])
        radius = inch * (np.ptp(block, axis=0) / inch).max() * 0.58
        lo, hi = center - radius, center + radius
        if branching:
            grids = {
                key: occupancy(models[key]["xy"], models[key]["counts"], lo, hi) for key in SDE
            }
            peak = max(h.max() for h in grids.values())
        bg = cloud[((cloud >= lo) & (cloud <= hi)).all(1)]
        bottom = 0.837 - i * 0.127 - height
        fig.text(0.022, bottom + 0.063, f"#{clone}", fontsize=15, weight="bold", color=DARK)
        fig.text(0.022, bottom + 0.04, "D2    D4    D6", fontsize=10.4, color=SUB)
        n4, n6 = (days == 4).sum(), (days == 6).sum()
        fig.text(0.022, bottom + 0.02, f"1   →   {n4 or '–'}   →   {n6}", fontsize=10.8, color=DARK)
        for j, (key, v) in enumerate(models.items()):
            ax = fig.add_axes([left + j * width + 0.003, bottom, width - 0.006, height])
            ax.set_facecolor("#f6f9fc")
            ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
            ax.scatter(*bg.T, s=1.12, linewidths=0, color="#9aabba", alpha=0.15, rasterized=True)
            if branching and key in grids:
                ax.imshow(
                    shade(grids[key] / peak),
                    origin="lower",
                    extent=[lo[0], hi[0], lo[1], hi[1]],
                    cmap=DENSITY,
                    vmin=0,
                    vmax=1,
                    aspect="auto",
                    interpolation="bilinear",
                    zorder=2,
                )
            else:
                traces(ax, v["xy"], v["prob"])
            marks(ax, case["real"], days)
            a = f"{v['w2_d4']:.2f}" if n4 else "–"
            day = arm_days.get(key)
            values = {4: f"D4  {a}", 6: f"D6  {v['w2_d6']:.2f}"}
            fig.text(
                left + (j + 0.5) * width,
                bottom - 0.015,
                values[day] if day else "      ".join(values.values()),
                ha="center",
                fontsize=10.7,
                color=colors.get(day, SUB),
            )
    fig.text(
        0.022,
        0.047,
        footer,
        fontsize=12,
        color=DARK,
    )
    fig.text(
        0.022,
        0.023,
        tr(
            "两版均从 D2 独立运行到 D6。右两列分别标出对应时点的 W₂。D6 参与训练。#3400 在 D4 未检出，横线表示缺少观测。",
            "Both models run from D2 to D6. The two rightmost columns label W₂ for their primary time points. D6 was used for fitting. Clone #3400 was undetected at D4.",
        ),
        fontsize=12,
        color=SUB,
    )
    save(fig, "sde_density_128" if branching else "ode_clones_2717_z_comparison", out)


def dual_plot(cases, out):
    """Mono–Neu expression axis, calculated before path projection into SPRING."""
    ode_names = BASELINES | get_names("ODE")
    methods = ("cospar", "mmd", "fc4_ode_no_z", "fc4_ode")
    fig, axes = plt.subplots(2, len(methods), figsize=(18, 8.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.10, right=0.971, top=0.78, bottom=0.176, hspace=0.18, wspace=0.09)
    fig.text(
        0.033,
        0.934,
        tr(
            "LARRY     /     5×256     /     双命运克隆的 ODE 轨迹",
            "LARRY     /     5×256     /     ODE paths in two dual-fate clones",
        ),
        color=DARK,
        weight="bold",
        size=20,
    )
    fig.text(
        0.033,
        0.884,
        tr(
            "投影至 D6 单核细胞均值（0）和中性粒细胞均值（1）的连线。两种命运的实测个体可在此区间之外。",
            "Projection onto the line connecting the mean D6 monocyte (0) and neutrophil (1) profiles. Individual cells can fall outside that interval.",
        ),
        color=SUB,
        size=12,
    )
    for i, c in enumerate((1438, 3400)):
        case = cases[c]
        real = np.column_stack([(case["days"] - 2) / 4, case["axis"]])
        axes[i, 0].set_ylabel(
            tr(f"克隆 #{c}\n表达投影", f"Clone #{c}\nExpression"), color=DARK, size=12, labelpad=10
        )
        for j, m in enumerate(methods):
            ax = axes[i, j]
            if not i:
                ax.set_title(
                    ode_names[m],
                    fontsize=14,
                    color={"fc4_ode": D4, "fc4_ode_no_z": D6}.get(m, DARK),
                    weight="bold",
                    pad=11,
                )
            v = case["models"][m]
            y = v["axis"]
            times = np.broadcast_to(np.linspace(0, 1, y.shape[1]), y.shape)
            traces(ax, np.stack([times, y], axis=-1), v["prob"])
            marks(ax, real, case["days"])
            ax.set_xlim(-0.05, 1.05)
            ax.set_xticks([0, 0.5, 1], ["D2", "D4", "D6"])
            ax.set_yticks([-0.5, 0, 0.5, 1])
            ax.tick_params(colors=SUB, labelsize=10)
            ax.spines[["top", "right"]].set_visible(False)
            for t in (0, 0.5, 1):
                ax.axvline(t, color="#cdd9e4", lw=0.8, zorder=0)
            for yy in (0, 1):
                ax.axhline(yy, color="#91a9bc", ls=(0, (4, 4)), lw=0.85, zorder=0)
    fig.text(
        0.033,
        0.093,
        tr(
            "深色实心点为 D2，蓝叉为 D4，绿圈为 D6 实测。#3400 在 D4 未检出。橙线上的圆点和三角形分别标记 D4 和 D6 预测。",
            "Observed cells: D2 (filled), D4 (cross), D6 (circle). Clone #3400 had no D4 cells. Orange circles and triangles mark D4 and D6 ODE predictions.",
        ),
        fontsize=11.8,
        color=SUB,
    )
    fig.text(
        0.033,
        0.047,
        tr(
            "种子 17   ·   D4 插值用有 z，D6 端点遵循度用无 z。有 z 时仅画概率 ≥ 1% 的去向，线宽随概率增加。各列均无随机分裂。",
            "Seed 17. Primary readouts use +z at D4 and −z at D6. For +z, paths with probability ≥ 1% are shown. Thicker lines indicate higher probability.",
        ),
        fontsize=11.8,
        color=SUB,
    )
    save(fig, "ode_dual_z_comparison", out)


def load_cases():
    """Join by clone, model and day. Check the projections against stored counts."""
    observed = read(DATA / "observed.csv.gz")
    ode = read(DATA / "ode.csv.gz")
    sde = read(DATA / "sde.csv.gz")
    scores = read(TABLES / "trajectory_clones.csv.gz")
    scores = scores.query("seed == 17").set_index(["method", "clone", "day"])
    cases = {}
    for clone in CASES:
        cells = observed[observed.clone == clone]
        cases[clone] = case = dict(
            real=cells[["x", "y"]].values,
            days=cells.day.values,
            axis=cells.axis_mono_neu.values,
            models={},
        )
        for key in [*BASELINES, *get_names("ODE"), *SDE]:
            model = case["models"][key] = {}
            for day in (4, 6):
                score = scores.loc[(key, clone, day)]
                assert score.n_obs == (cells.day == day).sum()
                model[f"w2_d{day}"] = np.sqrt(score.w2sq)
            if key in SDE:
                rows = sde[(sde.clone == clone) & (sde.method == key)]
                counts = rows.groupby(["step", "tree"]).size().unstack(fill_value=0)
                np.testing.assert_array_equal(counts.index, np.arange(4, 201, 4))
                assert counts.shape == (50, 128) and (counts.values > 0).all()
                assert rows.step.is_monotonic_increasing
                model.update(counts=counts.values, xy=rows[["x", "y"]].values)
                for step, day in [(100, 4), (200, 6)]:
                    assert counts.loc[step].mean() == scores.loc[(key, clone, day), "n_pred"]
            else:
                rows = ode[(ode.clone == clone) & (ode.method == key)].sort_values(["path", "step"])
                prob = rows.groupby("path").prob.first().to_numpy()
                np.testing.assert_allclose(prob.sum(), 1, rtol=0, atol=1e-10)
                np.testing.assert_array_equal(rows.step, np.tile(np.arange(201), len(prob)))
                show = np.argsort(prob)
                show = show[prob[show] >= LIMIT]
                model.update(
                    prob=prob[show],
                    xy=rows[["x", "y"]].values.reshape(-1, 201, 2)[show, ::2],
                    axis=rows.axis_mono_neu.values.reshape(-1, 201)[show],
                )
    return cases, observed[["x", "y"]].values


def paths(out):
    """Render dual-fate projections, ODE paths and branching densities."""
    cases, cloud = load_cases()
    dual_plot(cases, out)
    atlas_plot(cases, cloud, out, branching=False)
    atlas_plot(cases, cloud, out, branching=True)


def family_examples(out):
    """Plot only parent links recorded in the selected simulation."""
    trees = read(DATA / "trees.csv.gz")
    obs = read(DATA / "observed.csv.gz")
    fig, axes = plt.subplots(len(CASES), 2, figsize=(11.5, 13.4), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.105, right=0.965, top=0.89, bottom=0.095, hspace=0.28, wspace=0.07)
    fig.text(
        0.048,
        0.958,
        tr(
            "同一起点、同一分裂时刻下的两条模拟家系",
            "Paired simulations with matched division times",
        ),
        color=DARK,
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.048,
        0.933,
        tr(
            "每行选取后代数接近中位数的一棵树。两列使用同一树号。橙点为分裂，灰圈为同克隆实测细胞。",
            "Each pair shares a tree ID selected by median family size. Orange dots mark splits. Gray rings show observations.",
        ),
        color=SUB,
        fontsize=10.5,
    )
    for i, clone in enumerate(CASES):
        cells = obs.loc[obs.clone == clone]
        pair = trees[trees.clone == clone]
        assert pair.tree.nunique() == 1
        for j, key in enumerate(SDE):
            ax = axes[i, j]
            df = pair[pair.method == key]
            p = df.parent.to_numpy()[1:]
            np.testing.assert_array_equal(df.node, np.arange(len(df)))
            np.testing.assert_array_equal(df.step.values[p] + 1, df.step.values[1:])
            np.testing.assert_array_equal(
                np.bincount(p, minlength=len(df)), np.where(df.step < 200, df.children, 0)
            )
            xy = np.column_stack((2 + df.step / 50, df.axis_mono_neu))
            split = (df.children > 1) & (df.step < 200)
            color = [D4, D6][j]
            ax.add_collection(
                LineCollection(
                    np.stack([xy[p], xy[1:]], axis=1),
                    colors=color,
                    linewidths=1.35,
                    capstyle="round",
                )
            )
            ax.scatter(*xy[split].T, color=INK, s=15, zorder=4)
            ax.scatter(
                cells.day,
                cells.axis_mono_neu,
                s=37,
                edgecolor=SUB,
                facecolor="none",
                linewidth=1.25,
                zorder=3,
            )
            for level in (0, 1):
                ax.axhline(level, color="#cfd9e1", ls="--", lw=0.85, zorder=0)
            ax.set(xlim=(1.88, 6.12), xticks=[2, 4, 6], xticklabels=["D2", "D4", "D6"])
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(colors=SUB, labelsize=9)
            if not j:
                ax.set_ylabel(
                    f"#{clone}\n" + tr("树", "Tree") + f" {df.tree.iat[0]}",
                    color=DARK,
                    weight="bold",
                    fontsize=10,
                )
            if not i:
                ax.set_title(get_names("SDE")[key], fontsize=13, color=color, weight="bold")
    fig.text(
        0.048,
        0.043,
        tr(
            "纵轴为 D6 单核细胞中心（0）到中性粒细胞中心（1）的表达投影。实测点仅共享条形码，母女关系来自模拟。",
            "D6 expression projection: 0 = mean monocyte, 1 = mean neutrophil. Observations share the barcode. Parentage is simulated.",
        ),
        color=SUB,
        fontsize=10,
    )
    save(fig, "family_examples", out)


def family_hits(out):
    """Rate of reproducing at least two observed mature fates in one family."""
    table = read(TABLES / "tree_clones.csv")
    stats = read(TABLES / "families.csv").set_index("method")
    counts = table.groupby(["method", "clone"]).agg(
        hits=("hits", "sum"), eligible=("eligible", "sum"), n_obs=("n_obs", "first")
    )
    rates = (counts.hits / counts.eligible).unstack("method").sort_values("fc4")
    y = np.arange(len(rates))
    fig, ax = plt.subplots(figsize=(9.2, 9))
    fig.subplots_adjust(left=0.12, right=0.95, bottom=0.13, top=0.82)
    fig.text(
        0.043,
        0.94,
        tr(
            "D6 同一棵树覆盖两种实测成熟命运的比例",
            "Two observed mature fates in one simulated family",
        ),
        fontsize=17,
        color=DARK,
        weight="bold",
    )
    fig.text(
        0.043,
        0.905,
        tr(
            "25 个多命运克隆。每行合并三个种子，只计 D6 至少有两个存活后代的树。",
            "25 mixed-fate clones. Counts pool three seeds and require ≥2 surviving descendants at D6.",
        ),
        color=SUB,
        fontsize=10.5,
    )
    ax.hlines(y, rates.min(axis=1), rates.max(axis=1), color="#bac9d7", lw=1.7)
    for key, marker, color in zip(SDE, ["o", "D"], [D4, D6]):
        g = counts.loc[key]
        rate = np.average(g.hits / g.eligible, weights=g.n_obs)
        np.testing.assert_allclose(rate, stats.loc[key, "weighted_hit"], rtol=0, atol=1e-12)
        label = get_names("SDE")[key] + tr("    加权均值 ", "    weighted mean ") + f"{rate:.3%}"
        ax.scatter(
            rates[key],
            y,
            facecolors=color if key == "fc4" else "white",
            edgecolors=color,
            marker=marker,
            s=28 if key == "fc4" else 65,
            label=label,
            zorder=2,
        )
    ax.set_yticks(y, [f"#{c}" for c in rates.index])
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="x", color="#e6edf2", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=SUB, labelsize=9)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.018), ncol=2, fontsize=10, frameon=False)
    fig.text(
        0.043,
        0.05,
        tr(
            "按 D6 实测克隆细胞数加权。上图描述模拟后代与克隆观测的对应关系，真实母女关系未知。",
            "Means use D6 observed clone sizes. The barcodes do not establish true parent–daughter relationships.",
        ),
        color=SUB,
        fontsize=10,
    )
    save(fig, "family_hits", out)


def families(out):
    family_examples(out)
    family_hits(out)
