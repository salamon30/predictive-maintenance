"""Which sensors carry information about remaining life? (FD001)

Writes docs/sensors.md and two figures in docs/figures/:
  python -m pdm.explore
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from pdm.data import SENSORS, add_train_rul, load_split  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs" / "figures"

# Reference palette (dataviz skill, light mode)
BLUE = "#257de0"
MUTED = "#b8b8b8"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def sensor_table(train: pd.DataFrame) -> pd.DataFrame:
    """One row per sensor: how much it varies and how strongly it tracks RUL.

    Spearman (rank) correlation, because a sensor can drift steadily toward
    failure without doing so in a straight line."""
    rows = []
    for symbol, desc, unit in SENSORS:
        col = train[symbol]
        constant = col.nunique() <= 2  # P15 takes only two values in FD001
        rho = None if constant else col.corr(train["RUL"], method="spearman")
        rows.append(
            {
                "sensor": symbol,
                "description": desc,
                "unit": unit,
                "distinct_values": col.nunique(),
                "spearman_rul": rho,
                "constant": constant,
            }
        )
    return pd.DataFrame(rows)


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)


def plot_usefulness(table: pd.DataFrame, path: Path) -> None:
    t = table.assign(strength=table["spearman_rul"].abs().fillna(0)).sort_values("strength")
    fig, ax = plt.subplots(figsize=(7.5, 6.2), dpi=150)
    colors = [MUTED if c else BLUE for c in t["constant"]]
    ax.barh(t["sensor"], t["strength"], color=colors, height=0.62)
    for y, (_, r) in enumerate(t.iterrows()):
        if r["constant"]:
            ax.text(0.01, y, "constant: no information", va="center", fontsize=8, color=TEXT_2)
    ax.set_xlim(0, 0.8)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("|Spearman correlation with remaining useful life|", color=TEXT_2, fontsize=9)
    _style(ax)
    ax.tick_params(axis="y", labelsize=9, colors=TEXT)
    fig.suptitle("Which sensors track engine wear? (FD001, 100 training engines)",
                 x=0.02, ha="left", fontsize=12, color=TEXT, fontweight="bold")
    ax.set_title("7 of 21 sensors never change and are dropped before modelling",
                 loc="left", fontsize=9.5, color=TEXT_2)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def plot_degradation(train: pd.DataFrame, table: pd.DataFrame, path: Path,
                     sensors=("Ps30", "T50", "phi", "Nc"), n_engines: int = 25) -> None:
    """Each engine's sensor against cycles-before-failure, aligned at failure.

    Thin gray lines are individual engines; the blue line is the median over
    all 100 engines at each cycle-before-failure."""
    df = train.assign(before_failure=-train["RUL"])
    some_units = sorted(df["unit"].unique())[:n_engines]
    desc = dict(zip(table["sensor"], table["description"], strict=True))
    unit = dict(zip(table["sensor"], table["unit"], strict=True))
    rho = dict(zip(table["sensor"], table["spearman_rul"], strict=True))

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), dpi=150, sharex=True)
    for ax, s in zip(axes.flat, sensors, strict=True):
        for u in some_units:
            e = df[df["unit"] == u]
            ax.plot(e["before_failure"], e[s], color=MUTED, linewidth=0.6, alpha=0.7)
        med = df[df["before_failure"] >= -200].groupby("before_failure")[s].median()
        ax.plot(med.index, med.rolling(5, center=True, min_periods=1).mean(), color=BLUE, linewidth=2)
        ax.set_title(f"{s}: {desc[s]} ({unit[s]})", loc="left", fontsize=9.5, color=TEXT)
        ax.text(0.02, 0.92, f"Spearman with RUL: {rho[s]:+.2f}", transform=ax.transAxes,
                fontsize=8.5, color=TEXT_2)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlim(-250, 0)
        _style(ax)
    for ax in axes[1]:
        ax.set_xlabel("cycles before failure", color=TEXT_2, fontsize=9)
    fig.suptitle("Sensors drift as the engine approaches failure (FD001)",
                 x=0.02, ha="left", fontsize=12, color=TEXT, fontweight="bold")
    fig.text(0.02, 0.925,
             f"Gray: {n_engines} individual engines. Blue: median over all 100 engines. "
             "Nc (bottom right) drifts differently from engine to engine, so it tracks wear only weakly.",
             fontsize=9, color=TEXT_2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def write_markdown(table: pd.DataFrame, path: Path) -> None:
    t = table.sort_values("spearman_rul", key=lambda s: s.abs(), ascending=False, na_position="last")
    lines = [
        "# Sensors in FD001",
        "",
        "Generated by `python -m pdm.explore`. Names and units: Table 2 of Saxena et al. (2008).",
        "Spearman = rank correlation with remaining useful life over all training cycles.",
        "",
        "| Sensor | Description | Unit | Distinct values | Spearman with RUL | Used |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in t.iterrows():
        rho = "—" if pd.isna(r["spearman_rul"]) else f"{r['spearman_rul']:+.2f}"
        used = "no (constant)" if r["constant"] else "yes"
        cells = [r["sensor"], r["description"], r["unit"], r["distinct_values"], rho, used]
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    train = add_train_rul(load_split("FD001", "train"), cap=None)
    table = sensor_table(train)
    plot_usefulness(table, FIG_DIR / "sensor_usefulness.png")
    plot_degradation(train, table, FIG_DIR / "degradation_curves.png")
    write_markdown(table, ROOT / "docs" / "sensors.md")
    used = table.loc[~table["constant"], "sensor"].tolist()
    print(f"{len(used)} informative sensors: {', '.join(used)}")
    print(f"Dropped: {', '.join(table.loc[table['constant'], 'sensor'])}")


if __name__ == "__main__":
    main()
