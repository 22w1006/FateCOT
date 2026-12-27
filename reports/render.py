"""Rebuild report tables and optionally draw the undifferentiated-cell diagnostic."""

import argparse
import re
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports"
INPUT = REPORT / "inputs"
TABLES = REPORT / "tables"
BUILD = ROOT / "build"
SEEDS = (17, 18, 19)
LABELS = dict(
    ot="OT-CFM",
    lineage="LineageOT-CFM",
    moslin="Moslin + CFM",
    cospar="CoSpar + CFM",
    mmd="COT-MMD",
    fc4="FateCOT4",
)
ODE = {"fc4_ode": "FateCOT4 ODE · 有 z", "fc4_ode_no_z": "FateCOT4 ODE · 无 z"}
BASELINES = [method for method in LABELS if method != "fc4"]
KEY = ["method", "seed", "day"]
SCORE = ["sw2", "count", "clone_count", "w2", "js", "mae", "tv", "share_js"]
LINEAGE = ["min_cross", "pred_unresolved", "cross_conditional", "coverage"]


def label(k, z):
    if k == 4 and z:
        return "fc4"
    return f"x{k}_" + ("z" if z else "no_z")


def main_arm(day, *, ode=False):
    """D4 interpolation may use the endpoint code. D6 is evaluated without it."""
    if day not in (4, 6):
        raise ValueError(f"Unexpected evaluation day {day}")
    if ode:
        return "fc4_ode" if day == 4 else "fc4_ode_no_z"
    return label(4, day == 4)


SDE = {"fc4": "source_exp_z", "x4_no_z": "source_exp_no_z"}
ARMS = [*BASELINES, *ODE, *SDE]


SW = ("sw2", "全体 SW₂ ↓", ".5f", 0)
W = ("w2", "克隆 W₂ ↓", ".4f", 0)
JS = ("js", "命运 JS ↓", ".5f", 0)
MAE = ("mae", "计数 MAE ↓", ".4f", 0)
TV = ("tv", "丰度 TV ↓", ".2%", 0)
HIT = ("weighted_hit", "同树双命运 ↑", ".3%", "max")
SPATIAL = [SW, W, JS]


def rows(headers, records):
    return "\n".join(
        ["| " + " | ".join(headers) + " |", "|---|" + "---:|" * (len(headers) - 1)]
        + ["| " + " | ".join(record) + " |" for record in records]
    )


def comparison(data, labels, columns, title="方法", deviations=False, *, unranked=None):
    """Rank rounded means per column. Descriptive metrics and missing values are unranked."""
    cells = [[value] for value in labels.values()]
    groups = data.groupby("method")
    for field, header, fmt, goal in columns:
        col = groups[field]
        means = col.mean().loc[list(labels)]
        display = [format(0 if abs(v) < 1e-12 else v, fmt) if pd.notna(v) else "—" for v in means]

        def distance(s):
            if s == "—" or goal is None:
                return None
            v = Decimal(s.rstrip("%").replace(",", ""))
            return -v if goal == "max" else abs(v - Decimal(goal))

        exclude = unranked.get(field, ()) if unranked else ()
        dist = [None if m in exclude else distance(s) for m, s in zip(labels, display)]
        best = min((v for v in dist if v is not None), default=None)
        sd = col.std().loc[list(labels)] if deviations else [None] * len(labels)
        for line, text, d, spread in zip(cells, display, dist, sd):
            if pd.notna(spread) and format(spread, fmt) != format(0.0, fmt):
                text += " ± " + format(spread, fmt)
            line.append(f"**{text}**" if d is not None and d == best else text)
    return rows([title, *[h for _, h, _, _ in columns]], cells)


def counts(day):
    total, shared = (14325, 634) if day == 4 else (10285, 1991)
    return [
        ("count", f"全体数（{total:,}）", ",.1f", total),
        ("clone_count", f"共享数（{shared:,}）", ",.1f", shared),
    ]


def both_days(frame):
    left, right = (frame[frame.day == day].drop(columns="day") for day in (4, 6))
    return left.merge(right, on=["method", "seed"], suffixes=("_4", "_6"), validate="one_to_one")


def endpoints(specs):
    return [
        (f"{k}_{d}", f"D{d} {head}", fmt, target) for d in (4, 6) for k, head, fmt, target in specs
    ]


def diagnostics(pair):
    """Match the day-specific SDE to COT-MMD and the ODE with the same inputs."""
    result = []
    for day in (4, 6):
        main = main_arm(day)
        ode = main_arm(day, ode=True)
        for ref, name in [("mmd", "COT-MMD"), (ode, ODE[ode])]:
            data = pair[(pair.reference == ref) & (pair.method == main) & (pair.day == day)]
            data = data.set_index("metric", verify_integrity=True)
            line = [f"D{day} · " + ("有 z" if day == 4 else "无 z"), name]
            for key in ("w2", "js", "tv"):
                a = data.loc[key]
                factor = 100 if key == "tv" else 1
                fmt = ".2f" if key == "tv" else ".5f"
                delta, lo, hi = [format(v * factor, "+" + fmt) for v in [a.delta, a.lo, a.hi]]
                line.append(f"{delta} [{lo}, {hi}]")
            result.append(line)
    return rows(["分支 SDE", "参照", "Δ 克隆 W₂", "Δ 命运 JS", "Δ TV（百分点）"], result)


NAMES = (
    {m: LABELS[m] for m in BASELINES}
    | ODE
    | {"x4_no_z": "FateCOT4 分支 SDE · 无 z", "fc4": "FateCOT4 分支 SDE · 有 z"}
)
COND = {"fc4", "fc4_ode"}
VARIANTS = {
    "fc4_ode_no_z": "ODE · 无 z",
    "fc4_ode": "ODE · 有 z",
    "x4_no_z": "分支 SDE · 无 z",
    "fc4": "分支 SDE · 有 z",
}


def main_names(day):
    return {k: NAMES[k] for k in [*BASELINES, main_arm(day, ode=True), main_arm(day)]}


def tables(directory=TABLES):
    s, static, f, pairs, changes, alignment = [
        pd.read_csv(directory / (file + ".csv"), float_precision="round_trip")
        for file in ("trajectory", "static", "families", "paired", "capacity_change", "alignment")
    ]
    assert len(alignment) == 27 and set(alignment.method) == set(ARMS)
    assert alignment.groupby("seed").n.nunique().eq(1).all()
    assert alignment.groupby("seed").n.first().tolist() == [560, 557, 561]
    out = {}
    out["coupling"] = comparison(
        static[static.stage == "coupling"],
        LABELS,
        SPATIAL
        + [
            MAE,
            ("same_barcode", "同码质量 ↑", ".2%", "max"),
            ("type_support", "实测类型命中 ↑", ".2%", "max"),
        ],
        deviations=True,
    )
    for day in (4, 6):
        data = s[s.day == day].copy()
        names = main_names(day)
        out[f"cp{day}"] = comparison(
            static[(static.stage == "CP") & (static.day == day)],
            LABELS,
            SPATIAL + counts(day) + [MAE, TV],
            f"D{day} 条件路径",
        )
        out[f"expr{day}"] = comparison(data, names, SPATIAL, f"D{day} 生成轨迹", deviations=True)
        out[f"mass{day}"] = comparison(
            data,
            names,
            counts(day)
            + [
                MAE,
                TV,
                ("share_js", "丰度 JS ↓", ".5f", 0),
                ("rho", "占比 ρ ↑", ".4f", "max"),
                ("change_rho", "变化 ρ ↑", ".4f", "max"),
            ],
            f"D{day} 方法",
        )
        # Require all three seeds to define a conditional probability before ranking it.
        incomplete = data.groupby("method").cross_conditional.count()
        data.loc[data.method.isin(incomplete[incomplete < 3].index), "cross_conditional"] = np.nan
        out[f"lineage{day}"] = comparison(
            data,
            names,
            [
                ("min_cross", "最低冲突 % ↓", ".3f", 0),
                ("pred_unresolved", "未定 %", ".2f", None),
                ("cross_conditional", "前向违背 % ↓", ".3f", 0),
                ("coverage", "覆盖 %", ".3f", None),
            ],
            f"D{day} 方法",
        )

    out["grid"] = comparison(
        both_days(s),
        VARIANTS,
        endpoints(SPATIAL),
        "FateCOT4 ×4",
        unranked={field + "_6": COND for field, *_ in SPATIAL},
    )
    out["trees"] = comparison(
        f,
        {a: VARIANTS[a] for a in ("x4_no_z", "fc4")},
        [
            HIT,
            ("hit_clones", "命中克隆数 ↑", ",.0f", "max"),
            ("hits", "命中树数", ",.0f", None),
            ("eligible", "合格树数", ",.0f", None),
            ("hit_1438", "#1438", ".2%", None),
            ("hit_3400", "#3400", ".2%", None),
        ],
        "FateCOT4 ×4",
        unranked={"weighted_hit": COND, "hit_clones": COND},
    )
    out["paired"] = diagnostics(pairs)
    out["alignment"] = comparison(
        alignment,
        NAMES,
        [
            ("clone_tv", "克隆命运 TV ↓", ".5f", None),
            ("cell_tv", "起点命运 TV ↓", ".5f", None),
            ("top1", "首选命运一致率 ↑", ".2%", None),
        ],
        "D6 方法",
        deviations=True,
    )
    diff = both_days(changes).groupby("method").mean(numeric_only=True)
    out["width"] = rows(
        ["方法"] + [f"D{day} Δ{label}" for day in [4, 6] for label in ["SW₂", "W₂", "JS"]],
        [
            [name]
            + [
                format(diff.loc[m, f"{field}_{day}"], "+" + fmt)
                for day in [4, 6]
                for field, _, fmt, _ in SPATIAL
            ]
            for m, name in NAMES.items()
        ],
    )
    return out


def refresh(directory=TABLES):
    file = REPORT / "report.md"
    text = file.read_text()
    values = tables(directory)
    assert set(re.findall(r"<!-- (\w+) -->", text)) == set(values)
    for key, value in values.items():
        left, right = f"<!-- {key} -->", f"<!-- /{key} -->"
        assert text.count(left) == text.count(right) == 1
        text = re.sub(
            left + ".*?" + right, lambda _: left + "\n\n" + value + "\n\n" + right, text, flags=re.S
        )
    if text != file.read_text():
        raise ValueError("Published report differs from re-rendered tables.")
    BUILD.mkdir(exist_ok=True)
    body = "\n\n".join(f"## {name}\n\n{table}" for name, table in values.items())
    (BUILD / "tables.md").write_text(body + "\n")
    print(f"Verified {len(values)} Markdown tables against reports/report.md")


GROUPS = {
    "all": "全部检出克隆",
    "mature_only": "只检出成熟类型",
    "mixed": "成熟与未分化并存",
    "undiff_only": "只检出未分化",
    "Monocyte": "仅单核细胞",
    "Neutrophil": "仅中性粒细胞",
    "Baso": "仅嗜碱性粒细胞",
}
FIELDS = {
    "real": "原始注释",
    "leave_one_out": "实测重判",
    "coupling": "原始配对",
    "CP": "条件路径",
    "fc4_ode_no_z": "ODE 无 z",
    "x4_no_z": "SDE 无 z",
    "fc4_ode": "ODE 有 z",
    "fc4": "SDE 有 z",
}


def diagnostic():
    from matplotlib.colors import LinearSegmentedColormap

    from plots.style import DARK, OUT
    from plots.style import SUB as MUTED
    from plots.style import plt

    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(REPORT / "undifferentiated" / "groups.csv").set_index(["day", "group"])
    palette = LinearSegmentedColormap.from_list(
        "share", ["#f4f9fd", "#b1d6ee", "#519ace", "#135991", "#072e52"]
    )
    palette.set_bad("#f3f3f3")
    fig = plt.figure(figsize=(13.25, 9.45), facecolor="white")
    fig.text(
        0.031,
        0.95,
        "LARRY     /     各组克隆有多少概率落在未分化一类？",
        color=DARK,
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.031,
        0.909,
        "FateCOT4  5×256     ·     按当日实测细胞数加权，三个种子取均值。颜色越深，未分化比例越高。",
        fontsize=11.7,
        color=MUTED,
    )
    for day, y in ((4, 0.525), (6, 0.125)):
        tab = data.loc[day].loc[list(GROUPS)]
        field = "fc4" if day == 4 else "x4_no_z"
        values = tab[list(FIELDS)].values
        title = "D4    /    插值" if day == 4 else "D6    /    端点"
        fig.text(0.031, y + 0.309, title, color=DARK, weight="bold", fontsize=14)
        fig.text(0.211, y + 0.308, "克隆 / 细胞", ha="center", color=MUTED, fontsize=10)
        ax = fig.add_axes([0.26, y, 0.715, 0.294])
        ax.imshow(values, vmin=0, vmax=1, aspect="auto", interpolation="nearest", cmap=palette)
        ax.set_axis_off()
        for j, key in enumerate(FIELDS):
            focus = key == field
            ax.text(
                j,
                -0.94,
                FIELDS[key],
                ha="center",
                va="center",
                color="#007563" if focus else DARK,
                fontsize=11.2,
                weight="bold" if focus else "normal",
            )
        for ix, (name, row) in enumerate(tab.iterrows()):
            axis_y = y + 0.294 * (1 - (ix + 0.5) / len(tab))
            fig.text(
                0.031 if ix < 4 else 0.048,
                axis_y,
                GROUPS[name],
                color=DARK if ix < 4 else MUTED,
                va="center",
                fontsize=11,
                weight="bold" if ix in [0, 1] else "normal",
            )
            fig.text(
                0.211,
                axis_y,
                f"{int(row.clones)} / {int(row.cells):,}",
                ha="center",
                va="center",
                fontsize=10,
                color=MUTED,
            )
            for j, value in enumerate(values[ix]):
                ax.text(
                    j,
                    ix,
                    "—" if np.isnan(value) else f"{value:.1%}",
                    ha="center",
                    va="center",
                    color="white" if value >= 0.57 else DARK,
                    fontsize=10.8,
                    weight="bold" if ix in [0, 1] else "normal",
                )
        for j in range(7):
            ax.axvline(j + 0.5, color="white", lw=3.8 if j in [1, 3, 5] else 0.85)
        for i in range(6):
            ax.axhline(i + 0.5, color="white", lw=4 if i in [0, 3] else 0.9)
        fig.add_artist(
            plt.Line2D(
                [0.031, 0.252],
                [y + 0.294 * 3 / 7] * 2,
                transform=fig.transFigure,
                lw=0.7,
                color="#b1c5d5",
            )
        )
    fig.text(
        0.031,
        0.072,
        "末三行是“只检出成熟类型”的子集。实测重判时移除细胞自身，再取当天最近的 15 个实测细胞投票。",
        color=MUTED,
        fontsize=11,
    )
    fig.text(
        0.031,
        0.039,
        "原始配对只连接 D2 和 D6。绿色列名标出主比较。D6 有 z 的两列包含去向信息，仅供条件重建分析。",
        color=MUTED,
        fontsize=11,
    )
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"undifferentiated.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--diagnostic", action="store_true", help="Also plot undifferentiated shares"
    )
    args = parser.parse_args()
    refresh()
    if args.diagnostic:
        from plots.style import STYLE, plt

        with plt.rc_context(STYLE):
            diagnostic()
