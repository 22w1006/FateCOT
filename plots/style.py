"""Common paths, labels, palette and output formats."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import pandas as pd
from matplotlib import font_manager
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "plots" / "data"
TABLES = ROOT / "reports" / "tables"
OUT = ROOT / "build" / "figures"
BASELINES = dict(
    ot="OT-CFM",
    lineage="LineageOT-CFM",
    moslin="Moslin + CFM",
    cospar="CoSpar + CFM",
    mmd="COT-MMD",
)
CASES = (2717, 2437, 1438, 4868, 4178, 3400)
SDE = ("x4_no_z", "fc4")
DARK, SUB, D4, D6, INK = "#18344e", "#465f76", "#1f58bb", "#007865", "#bb580c"
FONTS = {f.name for f in font_manager.fontManager.ttflist}
CJK = next(
    (
        name
        for name in (
            "Noto Sans CJK SC",
            "Droid Sans Fallback",
            "PingFang SC",
            "SimHei",
            "Microsoft YaHei",
        )
        if name in FONTS
    ),
    None,
)
STYLE = {
    "font.family": ["DejaVu Sans"] + ([CJK] if CJK else []),
    "pdf.fonttype": 42,
    "axes.unicode_minus": False,
    "axes.edgecolor": "#aabccc",
    "axes.linewidth": 0.5,
}
LANG = "zh" if CJK else "en"


def tr(zh, en):
    return zh if LANG == "zh" else en


def names(model, *, short=False):
    base = "FateCOT4" if short else f"FateCOT4 {model}"
    no_z, z = SDE if model == "SDE" else ("fc4_ode_no_z", "fc4_ode")
    return {no_z: base + tr(" · 无 z", " −z"), z: base + tr(" · 有 z", " +z")}


def main_arm(day, *, ode=False):
    if ode:
        return "fc4_ode" if day == 4 else "fc4_ode_no_z"
    return "fc4" if day == 4 else "x4_no_z"


def read(file):
    return pd.read_csv(file, float_precision="round_trip")


def save(fig, filename, out, dpi=175, **kwargs):
    """Emit the two formats from the same canvas, then release the figure."""
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{filename}.{ext}", dpi=dpi, **kwargs)
    plt.close(fig)
    print(f"Saved {filename} (PNG, PDF)", flush=True)
