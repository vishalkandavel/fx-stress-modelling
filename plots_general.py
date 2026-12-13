import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "plots_general"
OUT.mkdir(exist_ok=True)

COUNTRIES = ["Brazil", "Russia", "India", "China", "SouthAfrica"]
COLORS = dict(zip(COUNTRIES, ["tab:blue", "tab:red", "tab:green",
                              "tab:orange", "tab:purple"]))
EVENTS = {
    "2008-09-15": "Lehman",
    "2010-05-02": "Greek debt",
    "2011-08-01": "Eurozone stress",
    "2013-05-22": "Taper tantrum",
    "2015-08-11": "RMB devaluation",
    "2018-08-10": "Turkey / Argentina",
    "2020-03-11": "COVID-19",
    "2022-02-24": "Russia-Ukraine",
}


def event_lines(ax, index, labels=False):
    for date_str, label in EVENTS.items():
        date = pd.Timestamp(date_str)
        if index.min() <= date <= index.max():
            ax.axvline(date, color="tab:red", linestyle="--", alpha=0.4, linewidth=0.8)
            if labels:
                ax.text(date, 0.98, label, transform=ax.get_xaxis_transform(),
                        rotation=90, va="top", ha="right", fontsize=7, alpha=0.85)


def find_peaks(systemic, stress, min_spacing=126, max_peaks=12):
    """Pick broad local maxima of a centred 21-day average.

    The centred average looks forward as well as back, so this is a
    retrospective description of history, never a real-time signal.
    """
    smooth = systemic.rolling(21, center=True, min_periods=11).mean()
    v = smooth.to_numpy()
    threshold = np.nanquantile(v, 0.90)

    candidates = [i for i in range(1, len(v) - 1)
                  if np.isfinite(v[i - 1:i + 2]).all()
                  and v[i] >= v[i - 1] and v[i] > v[i + 1] and v[i] >= threshold]

    selected = []
    for i in sorted(candidates, key=lambda j: v[j], reverse=True):
        if all(abs(i - j) >= min_spacing for j in selected):
            selected.append(i)
        if len(selected) >= max_peaks:
            break

    rows = []
    for i in selected:
        local = systemic.iloc[max(0, i - 15):i + 16]
        date = local.idxmax()
        values = stress.loc[date]
        row = {
            "Peak_date": date.date().isoformat(),
            "Systemic_peak": round(float(local.max()), 4),
            "Average_country_stress": round(float(values.mean()), 4),
            "Countries_above_0_8": int((values >= 0.8).sum()),
        }
        row.update({f"{c}_stress": round(float(values[c]), 3) for c in stress.columns})
        rows.append(row)

    peaks = pd.DataFrame(rows).sort_values("Systemic_peak", ascending=False)
    return smooth, peaks.reset_index(drop=True)


def plot_country_stress(stress):
    fig, axes = plt.subplots(len(stress.columns), 1, figsize=(14, 10), sharex=True)
    for ax, country in zip(axes, stress.columns):
        daily = stress[country]
        ax.plot(daily.index, daily, color=COLORS[country], linewidth=0.45, alpha=0.22)
        ax.plot(daily.index, daily.rolling(21, min_periods=10).mean(),
                color=COLORS[country], linewidth=1.15)
        ax.set_ylabel(country, rotation=0, ha="right", va="center", labelpad=12)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.22)
    axes[-1].set_xlabel("Date")
    fig.suptitle("BRICS country-level FX stress", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "01_country_stress.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_peaks(systemic, smooth, peaks, version):
    fig, ax = plt.subplots(figsize=(16, 7))
    ax.plot(systemic.index, systemic.to_numpy(), color="0.60", linewidth=0.55,
            alpha=0.55, label="Daily systemic stress")
    ax.plot(smooth.index, smooth.to_numpy(), color="tab:blue", linewidth=1.45,
            label="21-day centred average")
    event_lines(ax, systemic.index)
    for rank, row in peaks.head(6).iterrows():
        date, value = pd.Timestamp(row["Peak_date"]), float(row["Systemic_peak"])
        ax.scatter(date, value, s=35, color="black", zorder=5)
        offset = 32 if rank % 2 == 0 else -42
        ax.annotate(f"{date:%Y-%m-%d}\n{value:.3f}", xy=(date, value),
                    xytext=(8, offset), textcoords="offset points", fontsize=8,
                    va="bottom" if offset > 0 else "top",
                    arrowprops={"arrowstyle": "-", "lw": 0.7, "color": "0.25"})
    ax.set_title(f"BRICS systemic FX stress, major local peaks ({version} version)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Systemic FX stress")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "02_systemic_stress_peaks.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_average_vs_systemic(index, version):
    """Hollo figure 3: the index against its perfect-correlation upper bound."""
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(index.index, index["Perfect_Correlation_Benchmark"], color="0.6",
            linewidth=0.9, label="Upper bound: all correlations equal one")
    ax.plot(index.index, index["Systemic_FX_Stress"], color="tab:red",
            linewidth=1.0, label="Systemic FX stress")
    ax.set_title(f"How much the correlation adjustment removes ({version} version)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Stress")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "03_average_vs_systemic.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


def main():
    version = sys.argv[1] if len(sys.argv) > 1 else "ewma"
    for stale in OUT.iterdir():
        if stale.is_file():
            stale.unlink()

    index = pd.read_csv(ROOT / f"BRICS_CISS_{version}.csv",
                        index_col=0, parse_dates=True).sort_index()
    systemic = index["Systemic_FX_Stress"]
    stress = index[[f"{c}_Stress" for c in COUNTRIES]]
    stress.columns = COUNTRIES

    plot_country_stress(stress)
    smooth, peaks = find_peaks(systemic, stress)
    peaks.to_csv(OUT / "peak_episodes.csv", index=False)
    plot_peaks(systemic, smooth, peaks, version)
    plot_average_vs_systemic(index, version)

    print(f"Version: {version}\n")
    print(peaks.head(8).to_string(index=False))
    print(f"\nSaved outputs in {OUT}")


if __name__ == "__main__":
    main()
