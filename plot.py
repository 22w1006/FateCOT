"""Redraw the LARRY benchmark from compact tables on CPU."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import (
    FixedLocator,
    FuncFormatter,
    MaxNLocator,
    NullLocator,
    PercentFormatter,
)
from scipy.special import rel_entr

from plots import style, trajectories
from plots.style import (
    BASELINES,
    D6 as GREEN,
    DARK,
    DATA,
    SUB as MUTED,
    TABLES,
    main_arm,
    names,
    plt,
    read,
    save,
    tr,
)


BLUE, RUST = "#436886", "#b4592f"


def overview(out):
    """Compare 3×64 and 5×256 on matched seeds for the primary arms."""
    en = style.LANG == "en"
    df = pd.read_csv(TABLES / "capacity_change.csv")
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 7.9))
    fig.subplots_adjust(left=0.174, right=0.982, top=0.817, bottom=0.080, wspace=0.16, hspace=0.47)
    fig.text(
        0.02,
        0.949,
        (
            "LARRY     /     Expression and fate errors by network size"
            if en
            else "LARRY     /     主速度网络扩容后的表达和命运误差"
        ),
        size=18,
        color=DARK,
        weight="bold",
    )
    fig.text(
        0.02,
        0.901,
        (
            "Three-seed means. Lower is better. FateCOT4 uses z at D4 and no z at D6."
            if en
            else "各点为三种子均值，越靠左误差越低。D4 的 FateCOT4 使用去向条件，D6 关闭去向条件。"
        ),
        size=11,
        color=MUTED,
    )
    for x, name, color, marker in [(0.77, "3×64", "#8596A6", "o"), (0.865, "5×256", DARK, "o")]:
        fig.add_artist(
            Line2D(
                [x],
                [0.94],
                transform=fig.transFigure,
                ls="none",
                marker=marker,
                ms=8,
                mfc="white" if x == 0.77 else color,
                mec=color,
                mew=1.5,
            )
        )
        fig.text(x + 0.012, 0.94, name, va="center", color=color, size=12)
    for r, day in enumerate([4, 6]):
        labels = dict(BASELINES)
        for solver in ("ODE", "SDE"):
            method = main_arm(day, ode=solver == "ODE")
            labels[method] = names(solver)[method] if en or solver == "ODE" else "FateCOT4 分支 SDE"
        selection = df[(df.day == day) & df.method.isin(labels)]
        assert len(selection) == 21
        values = selection.groupby("method").mean(numeric_only=True).loc[list(labels)]
        y = np.arange(len(labels))[::-1]
        header = "D4 插值" if day == 4 else "D6 端点遵循度"
        if en:
            header = "D4 interpolation" if day == 4 else "D6 reconstruction"
        fig.text(0.02, 0.842 - 0.44 * r, header, size=12, color=DARK, weight="bold")
        for col, (key, title) in enumerate(
            [("sw2", "全体 SW₂"), ("w2", "克隆 W₂"), ("js", "克隆命运 JS")]
        ):
            if en:
                title = ["Population SW₂", "Clone W₂", "Clone fate JS"][col]
            ax = axes[r, col]
            ax.set_ylim(-0.62, len(y) - 0.4)
            ax.set_yticks(
                y,
                labels=(
                    [m if en else m.split(" · ")[0] for m in labels.values()] if col == 0 else []
                ),
            )
            ax.tick_params(length=0, colors=MUTED, pad=6, labelsize=10)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#e2e8ed", lw=0.85)
            for side, spine in ax.spines.items():
                spine.set_visible(side == "bottom")
            ax.axhline(1.5, color="#d0dbe2", ls="--", lw=0.8)
            before, after = [values[key + "_" + s].to_numpy() for s in ("small", "wide")]
            if day == 6 and key == "sw2":
                ax.set_xscale("log")
                ax.xaxis.set_major_locator(FixedLocator([0.04, 0.06, 0.1, 0.2, 0.4, 1.0]))
                ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
                ax.xaxis.set_minor_locator(NullLocator())
                ax.set_xlim(0.032, 1.15)
                title += "   ·   log scale" if en else "   ·   对数轴"
            else:
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
                ax.margins(x=0.09)
            ax.set_title(title, color=DARK, size=12, pad=10)
            ax.hlines(y, before, after, color="#97aaba", lw=1.8)
            ax.scatter(before, y, s=53, ec="#8296A6", fc="white", lw=1.5, zorder=3)
            colors = [BLUE] * 5 + [RUST, GREEN]
            ax.scatter(after, y, s=33, ec="white", fc=colors, lw=0.45, zorder=4)
            for label, color in zip(ax.get_yticklabels(), colors):
                label.set_color(color)
            if col == 0:
                for label in ax.get_yticklabels()[-2:]:
                    label.set_weight("bold")
    save(fig, "capacity", out, dpi=210, bbox_inches="tight", pad_inches=0.18)


def spread(centers, gap=0.036):
    """Separate short cell-type row labels without changing row order."""
    out = centers.copy()
    for i in range(1, len(out)):
        out[i] = max(out[i], out[i - 1] + gap)
    out[-1] = min(out[-1], 0.985)
    for i in range(len(out) - 2, -1, -1):
        out[i] = min(out[i], out[i + 1] - gap)
    return out


def draw_heatmap(out, filename, title, subtitle, panels, names, truth, scores, *, highlight="fc4"):
    """Show all detected clones, with scores averaged after per-seed evaluation."""
    assert highlight in names and set(names) == set(panels) == set(scores)
    fig = plt.figure(figsize=(3.9 + 2.08 * (len(names) + 1), 10.8), facecolor="white")
    fig.text(0.021, 0.944, title, color=DARK, fontsize=19, weight="bold")
    fig.text(0.021, 0.899, subtitle, fontsize=12, color=MUTED)
    fig.add_artist(plt.Line2D([0.021, 0.985], [0.872, 0.872], lw=0.8, color="#b5c3cc"))
    cols = [c for c in truth if c.startswith("p_")]
    types = [c[2:] for c in cols]
    data = truth[cols].to_numpy()
    winners = data.argmax(1)
    assert np.all(winners[1:] >= winners[:-1])
    counts = np.bincount(winners, minlength=len(cols))
    marks = counts.cumsum()[counts > 0]
    labels = [f"{name}  ({n})" for name, n in zip(types, counts) if n]
    centers = (marks - counts[counts > 0] / 2) / len(truth)
    left = 2.86 / fig.get_figwidth()
    width = (0.988 - left) / (len(names) + 1)
    for j, (key, name) in enumerate({"observed": tr("实测", "Observed"), **names}.items()):
        x = left + width * j
        ax = fig.add_axes([x, 0.225, width * 0.934, 0.518])
        q = data if key == "observed" else panels[key].loc[truth.clone, cols].to_numpy()
        assert q.shape == data.shape and np.isfinite(q).all() and np.min(q) >= -1e-12
        np.testing.assert_allclose(q.sum(1), 1, atol=2e-10, rtol=0)
        im = ax.imshow(
            q,
            aspect="auto",
            vmin=0,
            vmax=1,
            cmap="Blues",
            interpolation="nearest",
            rasterized=True,
        )
        ax.set_yticks([])
        ax.set_xticks(np.arange(len(cols)), types, rotation=67, ha="right", fontsize=8.8)
        ax.tick_params(length=0, pad=2.8)
        ax.get_xticklabels()[types.index("Undifferentiated")].set_color("#a0381a")
        for end in marks[:-1]:
            ax.axhline(end - 0.5, color="#6689a8", lw=0.55)
        if j == 0:
            for text, y0, y in zip(labels, centers, spread(centers)):
                ax.annotate(
                    text,
                    xy=(0, 1 - y0),
                    xytext=(-0.27, 1 - y),
                    xycoords="axes fraction",
                    textcoords="axes fraction",
                    fontsize=10,
                    ha="right",
                    va="center",
                    color=MUTED,
                    annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color="#708da7", lw=0.7, relpos=(1.0, 0.5)),
                )
            score = tr(
                f"{len(data)} 个克隆\n{int(truth.n_obs.sum()):,} 个细胞",
                f"{len(data)} clones\n{int(truth.n_obs.sum()):,} cells",
            )
        else:
            r = scores[key]
            score = f"JS   {r.js:.5f}\nW₂   {r.w2:.3f}"
        fig.text(
            x + 0.467 * width,
            0.829,
            name,
            ha="center",
            weight="bold",
            fontsize=11,
            color=GREEN if key == highlight else DARK,
        )
        fig.text(
            x + 0.467 * width, 0.773, score, ha="center", color=MUTED, fontsize=10, linespacing=1.4
        )
    fig.text(
        0.022, 0.07, tr("克隆内类型占比", "Type fraction"), color=DARK, weight="bold", fontsize=11
    )
    bar = fig.colorbar(
        im,
        cax=fig.add_axes([0.122, 0.062, 0.175, 0.016]),
        orientation="horizontal",
        ticks=np.linspace(0, 1, 5),
    )
    bar.ax.xaxis.set_major_formatter(PercentFormatter(1))
    bar.ax.tick_params(length=0, labelsize=9)
    fig.text(
        0.338,
        0.076,
        tr(
            "克隆按实测主类型分组，同组按条形码排序。棕色标签标出未分化细胞。所有面板采用相同的 0 至 100% 色标。",
            "Rows are grouped by dominant observed type, then sorted by barcode. Brown labels mark undifferentiated cells.",
        ),
        fontsize=11,
        color=MUTED,
    )
    fig.text(
        0.338,
        0.044,
        tr(
            "色块显示克隆内类型占比的均值。JS 与 W₂ 按当日实测细胞数加权，再对各次运行取平均。",
            "Colors show mean within-clone fractions. JS and W₂ are count-weighted within each run before averaging.",
        ),
        fontsize=11,
        color=MUTED,
    )
    save(fig, filename, out, dpi=180)


def load_panels():
    """Align on day and barcode. Validate each run before taking means."""
    data = read(DATA / "fates.csv.gz")
    static = read(DATA / "static_baselines.csv.gz")
    observed = data.query("stage == 'observed'").set_index(["day", "clone"])
    fractions = pd.concat([data.query("stage != 'observed'"), static], ignore_index=True)
    scores = pd.concat(
        [read(TABLES / "static.csv"), read(TABLES / "trajectory.csv").assign(stage="trajectory")]
    )
    keys = ["stage", "day", "method", "seed"]
    scores["seed"] = scores.seed.astype(str)
    fractions["seed"] = fractions.seed.astype(str)
    scores = scores.set_index(keys, verify_integrity=True)
    cols = list(observed.filter(regex="^p_").columns)
    frames = fractions.groupby(keys)
    assert set(frames.groups) == set(scores.index)
    for key, group in frames:
        ref = observed.loc[key[1]]
        table = group.set_index("clone", verify_integrity=True)
        assert set(table.index) == set(ref.index)
        p = ref[cols].to_numpy()
        q = table.loc[ref.index, cols].to_numpy()
        np.testing.assert_allclose(q.sum(1), 1, rtol=0, atol=2e-10)
        mid = (p + q) / 2
        js = np.average((rel_entr(p, mid) + rel_entr(q, mid)).sum(1) / 2, weights=ref.n_obs)
        np.testing.assert_allclose(js, scores.loc[key, "js"], atol=1e-9, rtol=0, err_msg=str(key))
    means = fractions.groupby(keys[:-1] + ["clone"])[cols].mean()
    scores = scores.groupby(level=keys[:-1])[["js", "w2"]].mean()
    return observed, means, scores


def heatmaps(out):
    """Compare coupling, conditional paths, trajectories and ODE/SDE variants."""
    observed, means, scores = load_panels()
    for day in (4, 6):
        truth = observed.loc[day].copy()
        truth["clone"] = truth.index
        p = truth.filter(regex="^p_").to_numpy()
        truth = truth.iloc[np.lexsort((truth.clone, p.argmax(1)))]

        def render(stage, tag, title, subtitle, labels, primary="fc4"):
            group = (stage, day)
            draw_heatmap(
                out,
                tag,
                f"LARRY     /     {title}",
                subtitle,
                {m: means.loc[group + (m,)] for m in labels},
                labels,
                truth,
                {m: scores.loc[group + (m,)] for m in labels},
                highlight=primary,
            )

        static_labels = BASELINES | {"fc4": "FateCOT4"}
        if day == 6:
            render(
                "coupling",
                "coupling_six_methods",
                tr("D2 → D6     静态配对", "D2 → D6     Coupling"),
                tr(
                    "按 D6 实测类型汇总配对质量。FateCOT4 的联合求解与固定倍率重配均使用 ×4 权重。",
                    "Mass assigned to observed D6 types. Both stages of FateCOT4 use the ×4 MMD weight.",
                ),
                static_labels,
            )
        render(
            "CP",
            f"cp_d{day}",
            tr(f"D{day}     条件路径", f"D{day}     Conditional paths"),
            tr(
                "按条件路径上的质量加权。类型由同日 15 个实测近邻估计。D6 已参与配对。",
                "Type fractions are estimated from 15 same-day neighbors and weighted by path mass. Couplings use D6 data.",
            ),
            static_labels,
        )
        primary, ode = main_arm(day), main_arm(day, ode=True)
        mode = (
            tr("D4 中间时点插值", "D4 interpolation")
            if day == 4
            else tr("D6 端点遵循度", "D6 endpoint reconstruction")
        )
        condition = (
            tr("FateCOT4 的两个速度场都接收去向条件。", "Both FateCOT4 models use z. ")
            if day == 4
            else tr(
                "FateCOT4 推断时关闭去向条件。D6 已参与配对和训练。",
                "No z at inference. D6 informed fitting. ",
            )
        )
        render(
            "trajectory",
            f"prediction_main_d{day}",
            mode + tr("     5×256 轨迹比较", "     5×256 trajectories"),
            condition
            + tr(
                "所有主速度网络均为五层，每层 256 个单元。按生成位置的 15 个实测近邻估计类型。",
                "All main velocity networks use five layers of width 256. Type fractions use 15 observed neighbors.",
            ),
            BASELINES | {ode: names("ODE")[ode], primary: names("SDE")[primary]},
            primary,
        )
        render(
            "trajectory",
            f"fatecot4_ablation_d{day}",
            mode + "     FateCOT4 · 5×256",
            tr(
                "四组均使用同一 ×4 配对。绿色标出主比较采用的分支 SDE。D6 有 z 的结果仅供机制分析。",
                "All four models share one ×4 coupling per seed. Green marks the primary branching SDE. D6 +z is conditional.",
            ),
            names("ODE") | names("SDE"),
            primary,
        )


def main():
    tasks = {
        "overview": overview,
        "heatmaps": heatmaps,
        "paths": trajectories.paths,
        "families": trajectories.families,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["all", *tasks], nargs="?", default="all")
    parser.add_argument("--out", type=Path, default=style.OUT)
    parser.add_argument("--lang", choices=["zh", "en"], default=style.LANG)
    args = parser.parse_args()
    if args.lang == "zh" and not style.CJK:
        parser.error(
            "Chinese labels need a CJK font such as Noto Sans CJK SC. Use --lang en to switch."
        )
    style.LANG = args.lang
    args.out.mkdir(exist_ok=True, parents=True)
    with plt.rc_context(style.STYLE):
        for name, draw in tasks.items():
            if args.task in ("all", name):
                draw(args.out)


if __name__ == "__main__":
    main()
