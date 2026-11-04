
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "plots_general"
OUT.mkdir(parents=True, exist_ok=True)

COUNTRIES = ["Brazil", "Russia", "India", "China", "SouthAfrica"]
COLORS = {
    "Brazil": "tab:blue",
    "Russia": "tab:red",
    "India": "tab:green",
    "China": "tab:orange",
    "SouthAfrica": "tab:purple",
}
EVENTS = {
    "2007-08-01": "Global Financial Crisis",
    "2008-09-15": "Lehman",
    "2010-05-02": "Eurozone / Greek debt",
    "2011-08-01": "Eurozone stress",
    "2015-08-11": "RMB devaluation",
    "2020-03-11": "COVID-19",
    "2022-02-24": "Russia-Ukraine",
}


def load_inputs():
    stress_path = ROOT / "BRICS_Country_FX_Stress_ExpandingCDF.csv"
    ciss_path = ROOT / "BRICS_CISS_FX.csv"
    for path in (stress_path, ciss_path):
        if not path.exists():
            raise FileNotFoundError(f"Required input not found: {path.name}")

    stress = pd.read_csv(stress_path, index_col=0, parse_dates=True)
    missing = [c for c in COUNTRIES if c not in stress.columns]
    if missing:
        raise ValueError(f"Missing country columns in stress CSV: {missing}")
    stress = stress[COUNTRIES].dropna().sort_index()

    ciss = pd.read_csv(ciss_path, index_col=0, parse_dates=True).sort_index()
    if "Systemic_FX_Stress" not in ciss.columns:
        raise ValueError("BRICS_CISS_FX.csv must contain Systemic_FX_Stress")

    idx = stress.index.intersection(ciss.index)
    if idx.empty:
        raise ValueError("The country-stress and CISS files have no common dates")
    return stress.loc[idx], ciss.loc[idx, ["Systemic_FX_Stress"]]


def add_event_lines(ax, index, labels=True):
    for date_str, label in EVENTS.items():
        date = pd.Timestamp(date_str)
        if index.min() <= date <= index.max():
            ax.axvline(date, color="tab:red", linestyle="--", alpha=0.4, linewidth=0.8)
            if labels:
                ax.text(
                    date, 0.98, label, transform=ax.get_xaxis_transform(),
                    rotation=90, va="top", ha="right", fontsize=7, alpha=0.85,
                )


def detect_peaks(systemic, stress_frame, min_spacing=126, max_peaks=12):
    """Select broad local maxima and report nearby highest daily values.

    The centred rolling mean is retrospective and is used only for descriptive
    historical peak identification, never as a real-time signal.
    """
    smooth = systemic.rolling(21, center=True, min_periods=11).mean()
    vals = smooth.to_numpy(dtype=float)
    candidates = []
    for i in range(1, len(vals) - 1):
        if (
            np.isfinite(vals[i - 1]) and np.isfinite(vals[i])
            and np.isfinite(vals[i + 1]) and vals[i] >= vals[i - 1]
            and vals[i] > vals[i + 1] and vals[i] >= 0.10
        ):
            candidates.append(i)

    selected = []
    for i in sorted(candidates, key=lambda j: vals[j], reverse=True):
        if all(abs(i - j) >= min_spacing for j in selected):
            selected.append(i)
        if len(selected) >= max_peaks:
            break

    rolling_corr = stress_frame.rolling(60).corr()
    rows = []
    n = stress_frame.shape[1]
    upper = np.triu_indices(n, k=1)
    for i in selected:
        lo, hi = max(0, i - 15), min(len(systemic), i + 16)
        local = systemic.iloc[lo:hi]
        daily_date = local.idxmax()
        daily_value = float(local.max())
        country_values = stress_frame.loc[daily_date]
        corr = rolling_corr.loc[daily_date].to_numpy(dtype=float)
        corr_values = corr[upper]
        rows.append({
            "Smoothed_Peak_Date": smooth.index[i].date().isoformat(),
            "Smoothed_21obs_Peak": float(smooth.iloc[i]),
            "Daily_Peak_Date": daily_date.date().isoformat(),
            "Daily_Systemic_Peak": daily_value,
            "Average_Country_Stress": float(country_values.mean()),
            "Average_60obs_OffDiagonal_Correlation": (
                float(np.nanmean(corr_values)) if np.isfinite(corr_values).any() else np.nan
            ),
            "Countries_With_Stress_Above_0_8": int((country_values >= 0.8).sum()),
        })
        rows[-1].update({f"{country}_Stress": float(country_values[country]) for country in stress_frame.columns})

    cols = [
        "Smoothed_Peak_Date", "Smoothed_21obs_Peak", "Daily_Peak_Date",
        "Daily_Systemic_Peak", "Average_Country_Stress",
        "Average_60obs_OffDiagonal_Correlation", "Countries_With_Stress_Above_0_8",
    ] + [f"{c}_Stress" for c in stress_frame.columns]
    peaks = pd.DataFrame(rows, columns=cols)
    if not peaks.empty:
        peaks = peaks.sort_values("Daily_Systemic_Peak", ascending=False).reset_index(drop=True)
    return smooth, peaks


def plot_country_stress(stress):
    # One figure with five compact panels; faint daily values + smoothed trend.
    fig, axes = plt.subplots(5, 1, figsize=(14, 10), sharex=True)
    for ax, country in zip(axes, COUNTRIES):
        daily = stress[country]
        smooth = daily.rolling(21, min_periods=10).mean()
        ax.plot(daily.index, daily, color=COLORS[country], linewidth=0.45, alpha=0.22)
        ax.plot(smooth.index, smooth, color=COLORS[country], linewidth=1.15)
        ax.set_ylabel(country, rotation=0, ha="right", va="center", labelpad=12)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.22)
    axes[-1].set_xlabel("Date")
    fig.suptitle("BRICS Country-Level FX Stress", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "01_country_stress.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

def plot_events(systemic):
    # Legacy/original event plot retained.
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(systemic.index, systemic, color="black", linewidth=1.2)
    add_event_lines(ax, systemic.index, labels=True)
    ax.set_title("BRICS Systemic FX Stress and Major Financial Events")
    ax.set_xlabel("Date")
    ax.set_ylabel("Systemic FX Stress")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "BRICS_CISS_FX_Events_Original.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Cleaner version, with peak context shown separately in its own figure.
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(systemic.index, systemic.values, color="black", linewidth=0.9, label="Systemic FX stress")
    add_event_lines(ax, systemic.index, labels=False)
    ax.set_title("BRICS Systemic FX Stress with Historical Event References")
    ax.set_xlabel("Date")
    ax.set_ylabel("Systemic FX Stress")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "BRICS_CISS_FX_Events.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_average_vs_systemic(stress, systemic):
    average = stress.mean(axis=1)
    comparison = pd.DataFrame({"Average_Country_Stress": average, "Systemic_FX_Stress": systemic}).dropna()

    # Legacy/original comparison retained.
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(comparison.index, comparison["Average_Country_Stress"], color="tab:blue", linewidth=1,
            label="Average Country Stress")
    ax.plot(comparison.index, comparison["Systemic_FX_Stress"], color="tab:red", linewidth=1.2,
            label="Systemic FX Stress")
    ax.set_title("Average Country Stress vs Systemic FX Stress")
    ax.set_xlabel("Date")
    ax.set_ylabel("Stress")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "BRICS_Stress_vs_CISS_Original.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Enhanced comparison with an interpretation caveat.
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(comparison.index, comparison["Average_Country_Stress"], color="tab:blue", linewidth=0.9,
            alpha=0.7, label="Average country stress (arithmetic mean)")
    ax.plot(comparison.index, comparison["Systemic_FX_Stress"], color="tab:red", linewidth=1.0,
            label="Systemic FX stress (correlation-adjusted quadratic form)")
    ax.set_title("Average Country Stress vs Systemic FX Stress")
    ax.set_xlabel("Date")
    ax.set_ylabel("Stress")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(True, alpha=0.25)
    ax.text(0.995, 0.015,
            "Different constructions and scales: levels should not be interpreted as directly comparable.",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="0.35")
    fig.tight_layout()
    fig.savefig(OUT / "BRICS_Stress_vs_CISS.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return comparison


def plot_peak_chart(systemic, smooth, peaks):
    fig, ax = plt.subplots(figsize=(16, 7))
    ax.plot(systemic.index, systemic.values, color="0.60", linewidth=0.55, alpha=0.55,
            label="Daily systemic stress")
    ax.plot(smooth.index, smooth.values, color="tab:blue", linewidth=1.45,
            label="21-observation centred average")
    add_event_lines(ax, systemic.index, labels=False)
    for rank, row in peaks.head(6).iterrows():
        date = pd.Timestamp(row["Daily_Peak_Date"])
        value = float(row["Daily_Systemic_Peak"])
        ax.scatter(date, value, s=35, color="black", zorder=5)
        offset = 32 if rank % 2 == 0 else -42
        ax.annotate(f"{date:%Y-%m-%d}\n{value:.3f}", xy=(date, value), xytext=(8, offset),
                    textcoords="offset points", fontsize=8, ha="left",
                    va="bottom" if offset > 0 else "top",
                    arrowprops={"arrowstyle": "-", "lw": 0.7, "color": "0.25"})
    ax.set_title("BRICS Systemic FX Stress: Major Local Peaks")
    ax.set_xlabel("Date")
    ax.set_ylabel("Systemic FX Stress")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left")
    ax.text(0.995, 0.015,
            "Peak detection: centred 21-observation mean; 126-observation minimum spacing.\n"
            "Centred smoothing is retrospective, not a real-time signal.",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="0.35")
    fig.tight_layout()
    fig.savefig(OUT / "02_systemic_stress_peaks.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    # Clear stale files from earlier versions so the folder stays minimal.
    for old_file in OUT.iterdir():
        if old_file.is_file():
            old_file.unlink()

    stress, ciss = load_inputs()
    systemic = ciss["Systemic_FX_Stress"].dropna()
    stress = stress.loc[systemic.index]
    plot_country_stress(stress)
    smooth, peaks = detect_peaks(systemic, stress)
    peaks.to_csv(OUT / "peak_episodes.csv", index=False, float_format="%.6f")
    plot_peak_chart(systemic, smooth, peaks)

    print(f"General plots saved in: {OUT}")
    print("Generated files:")
    for path in sorted(OUT.iterdir()):
        print(f"  {path.name}")
    print("\nLargest systemic peak episodes:")
    cols = ["Daily_Peak_Date", "Daily_Systemic_Peak", "Average_Country_Stress",
            "Average_60obs_OffDiagonal_Correlation", "Countries_With_Stress_Above_0_8"]
    if not peaks.empty:
        print(peaks[cols].head(8).to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
