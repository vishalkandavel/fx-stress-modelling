
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "plots_no_russia"
OUT.mkdir(parents=True, exist_ok=True)

ALL_COUNTRIES = ["Brazil", "Russia", "India", "China", "SouthAfrica"]
COUNTRIES = ["Brazil", "India", "China", "SouthAfrica"]
COLORS = {
    "Brazil": "tab:blue",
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


def load_stress():
    path = ROOT / "BRICS_Country_FX_Stress_ExpandingCDF.csv"
    if not path.exists():
        raise FileNotFoundError(f"Required input not found: {path.name}")
    stress = pd.read_csv(path, index_col=0, parse_dates=True)
    missing = [c for c in ALL_COUNTRIES if c not in stress.columns]
    if missing:
        raise ValueError(f"Missing country columns in stress CSV: {missing}")
    return stress[ALL_COUNTRIES].dropna().sort_index()


def load_original_ciss():
    path = ROOT / "BRICS_CISS_FX.csv"
    if not path.exists():
        raise FileNotFoundError(f"Required input not found: {path.name}")
    ciss = pd.read_csv(path, index_col=0, parse_dates=True).sort_index()
    if "Systemic_FX_Stress" not in ciss.columns:
        raise ValueError("BRICS_CISS_FX.csv must contain Systemic_FX_Stress")
    return ciss["Systemic_FX_Stress"]


def calculate_systemic_index(stress_frame, window=60):
    """Recalculate CISS-style systemic index for the supplied country set."""
    rolling_corr = stress_frame.rolling(window).corr()
    n = stress_frame.shape[1]
    weights = np.ones(n, dtype=float) / n
    result = pd.Series(index=stress_frame.index, dtype=float, name="Systemic_FX_Stress")

    for date in stress_frame.index:
        try:
            corr = rolling_corr.loc[date].to_numpy(dtype=float)
            if corr.shape != (n, n) or not np.isfinite(corr).all():
                continue
            scores = stress_frame.loc[date].to_numpy(dtype=float)
            weighted = weights * scores
            result.loc[date] = weighted @ corr @ weighted
        except (KeyError, ValueError, TypeError):
            continue
    return result.dropna()


def add_event_lines(ax, index, labels=False):
    for date_str, label in EVENTS.items():
        date = pd.Timestamp(date_str)
        if index.min() <= date <= index.max():
            ax.axvline(date, color="tab:red", linestyle="--", alpha=0.4, linewidth=0.8)
            if labels:
                ax.text(date, 0.98, label, transform=ax.get_xaxis_transform(),
                        rotation=90, va="top", ha="right", fontsize=7, alpha=0.85)


def detect_peaks(systemic, stress_frame, min_spacing=126, max_peaks=12):
    smooth = systemic.rolling(21, center=True, min_periods=11).mean()
    vals = smooth.to_numpy(dtype=float)
    candidates = []
    for i in range(1, len(vals) - 1):
        if (np.isfinite(vals[i - 1]) and np.isfinite(vals[i]) and np.isfinite(vals[i + 1])
                and vals[i] >= vals[i - 1] and vals[i] > vals[i + 1] and vals[i] >= 0.10):
            candidates.append(i)
    selected = []
    for i in sorted(candidates, key=lambda j: vals[j], reverse=True):
        if all(abs(i - j) >= min_spacing for j in selected):
            selected.append(i)
        if len(selected) >= max_peaks:
            break

    corr_all = stress_frame.rolling(60).corr()
    upper = np.triu_indices(stress_frame.shape[1], k=1)
    rows = []
    for i in selected:
        local = systemic.iloc[max(0, i - 15):min(len(systemic), i + 16)]
        date = local.idxmax()
        daily_value = float(local.max())
        country_values = stress_frame.loc[date]
        corr = corr_all.loc[date].to_numpy(dtype=float)[upper]
        row = {
            "Smoothed_Peak_Date": smooth.index[i].date().isoformat(),
            "Smoothed_21obs_Peak": float(smooth.iloc[i]),
            "Daily_Peak_Date": date.date().isoformat(),
            "Daily_Systemic_Peak": daily_value,
            "Average_Country_Stress_Ex_Russia": float(country_values.mean()),
            "Average_60obs_OffDiagonal_Correlation_Ex_Russia": (
                float(np.nanmean(corr)) if np.isfinite(corr).any() else np.nan
            ),
            "Countries_With_Stress_Above_0_8": int((country_values >= 0.8).sum()),
        }
        row.update({f"{c}_Stress": float(country_values[c]) for c in stress_frame.columns})
        rows.append(row)
    columns = ["Smoothed_Peak_Date", "Smoothed_21obs_Peak", "Daily_Peak_Date",
               "Daily_Systemic_Peak", "Average_Country_Stress_Ex_Russia",
               "Average_60obs_OffDiagonal_Correlation_Ex_Russia",
               "Countries_With_Stress_Above_0_8"] + [f"{c}_Stress" for c in stress_frame.columns]
    peaks = pd.DataFrame(rows, columns=columns)
    if not peaks.empty:
        peaks = peaks.sort_values("Daily_Systemic_Peak", ascending=False).reset_index(drop=True)
    return smooth, peaks


def plot_country_stress(stress):
    # One figure with four compact panels; faint daily values + smoothed trend.
    fig, axes = plt.subplots(4, 1, figsize=(14, 9), sharex=True)
    for ax, country in zip(axes, COUNTRIES):
        daily = stress[country]
        smooth = daily.rolling(21, min_periods=10).mean()
        ax.plot(daily.index, daily, color=COLORS[country], linewidth=0.45, alpha=0.22)
        ax.plot(smooth.index, smooth, color=COLORS[country], linewidth=1.15)
        ax.set_ylabel(country, rotation=0, ha="right", va="center", labelpad=12)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.22)
    axes[-1].set_xlabel("Date")
    fig.suptitle("BRICS Country-Level FX Stress (Excluding Russia)", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "01_country_stress_ex_russia.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

def plot_four_country_events(systemic):
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(systemic.index, systemic.values, color="black", linewidth=1.0)
    add_event_lines(ax, systemic.index, labels=True)
    ax.set_title("BRICS Systemic FX Stress Excluding Russia and Historical Events")
    ax.set_xlabel("Date")
    ax.set_ylabel("Four-Country Systemic FX Stress")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "BRICS_CISS_FX_Events_Ex_Russia.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_four_country_average_vs_systemic(stress, systemic):
    comparison = pd.DataFrame({
        "Average_Country_Stress_Ex_Russia": stress.mean(axis=1),
        "Systemic_FX_Stress_Ex_Russia": systemic,
    }).dropna()
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(comparison.index, comparison.iloc[:, 0], color="tab:blue", linewidth=0.9,
            label="Average country stress (4-country mean)")
    ax.plot(comparison.index, comparison.iloc[:, 1], color="tab:red", linewidth=1.0,
            label="Systemic FX stress (4-country CISS-style index)")
    ax.set_title("Average Country Stress vs Systemic FX Stress (Excluding Russia)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Stress")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(True, alpha=0.25)
    ax.text(0.995, 0.015,
            "Different constructions and scales: levels should not be interpreted as directly comparable.",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="0.35")
    fig.tight_layout()
    fig.savefig(OUT / "BRICS_Stress_vs_CISS_Ex_Russia.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return comparison


def plot_average_stress_russia_impact(comparison):
    """Show the five-country and four-country mean, then their difference."""
    fig, axes = plt.subplots(2, 1, figsize=(15, 9), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1]})
    axes[0].plot(comparison.index, comparison["Average_Stress_All_5"], linewidth=0.95,
                 label="Average stress: all 5 countries")
    axes[0].plot(comparison.index, comparison["Average_Stress_Excluding_Russia"], linewidth=0.95,
                 label="Average stress: excluding Russia")
    axes[0].set_title("Russia's Effect on the Average BRICS Country-Level FX Stress")
    axes[0].set_ylabel("Average country stress")
    axes[0].set_ylim(0, 1)
    axes[0].legend(loc="upper right")
    axes[0].grid(True, alpha=0.25)

    # Positive values mean Russia raises the five-country average relative to
    # the four-country average; negative values mean it lowers that average.
    difference = comparison["Average_Stress_All_5"] - comparison["Average_Stress_Excluding_Russia"]
    axes[1].axhline(0, color="black", linewidth=0.8, alpha=0.7)
    axes[1].plot(comparison.index, difference, color="tab:purple", linewidth=0.8,
                 label="All-5 mean minus excluding-Russia mean")
    axes[1].set_ylabel("Difference")
    axes[1].set_xlabel("Date")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.25)
    axes[1].text(0.995, 0.03,
                 "Above zero: Russia raises the mean. Below zero: Russia lowers the mean.",
                 transform=axes[1].transAxes, ha="right", va="bottom", fontsize=8, color="0.35")
    fig.tight_layout()
    fig.savefig(OUT / "BRICS_Average_Stress_Russia_Impact.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_russia_exclusion_comparison(comparison):
    fig, axes = plt.subplots(2, 1, figsize=(15, 10), sharex=True)
    axes[0].plot(comparison.index, comparison["Average_Stress_All_5"], linewidth=1.0,
                 label="Mean country stress: all 5 BRICS")
    axes[0].plot(comparison.index, comparison["Average_Stress_Excluding_Russia"], linewidth=1.0,
                 label="Mean country stress: excluding Russia")
    axes[0].set_title("Effect of Excluding Russia from BRICS FX Stress")
    axes[0].set_ylabel("Arithmetic mean stress")
    axes[0].set_ylim(0, 1)
    axes[0].legend(loc="upper right")
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(comparison.index, comparison["CISS_All_5_Original"], linewidth=1.0,
                 label="Systemic FX stress: all 5 BRICS")
    axes[1].plot(comparison.index, comparison["CISS_Excluding_Russia_4"], linewidth=1.0,
                 label="Systemic FX stress: excluding Russia (4 countries)")
    axes[1].set_ylabel("Systemic FX stress")
    axes[1].set_xlabel("Date")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.25)
    axes[1].text(0.995, 0.02,
                 "Four-country index recomputed with its own 60-observation correlations and equal 1/4 weights.",
                 transform=axes[1].transAxes, ha="right", va="bottom", fontsize=8, color="0.35")
    fig.tight_layout()
    fig.savefig(OUT / "03_russia_exclusion_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_four_country_peaks(systemic, smooth, peaks):
    fig, ax = plt.subplots(figsize=(16, 7))
    ax.plot(systemic.index, systemic.values, color="0.60", linewidth=0.55, alpha=0.55,
            label="Daily four-country systemic stress")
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
    ax.set_title("BRICS Systemic FX Stress Excluding Russia: Major Peaks")
    ax.set_xlabel("Date")
    ax.set_ylabel("Four-Country Systemic FX Stress")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left")
    ax.text(0.995, 0.015,
            "Four-country index: equal 1/4 weights and 60-observation rolling correlations.\n"
            "Peak detection uses centred smoothing and is retrospective.",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="0.35")
    fig.tight_layout()
    fig.savefig(OUT / "02_systemic_stress_peaks_ex_russia.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    # Clear stale files from earlier versions so the folder stays minimal.
    for old_file in OUT.iterdir():
        if old_file.is_file():
            old_file.unlink()

    stress_all = load_stress()
    original_ciss = load_original_ciss()
    stress_four = stress_all[COUNTRIES]
    ciss_five_recomputed = calculate_systemic_index(stress_all[ALL_COUNTRIES])
    ciss_four = calculate_systemic_index(stress_four)

    comparison = pd.DataFrame({
        "Average_Stress_All_5": stress_all[ALL_COUNTRIES].mean(axis=1),
        "Average_Stress_Excluding_Russia": stress_four.mean(axis=1),
        "CISS_All_5_Original": original_ciss,
        "CISS_All_5_Recomputed": ciss_five_recomputed,
        "CISS_Excluding_Russia_4": ciss_four,
    }).dropna()
    comparison["Change_in_Average_Stress"] = (
        comparison["Average_Stress_Excluding_Russia"] - comparison["Average_Stress_All_5"]
    )
    comparison["Change_in_CISS"] = (
        comparison["CISS_Excluding_Russia_4"] - comparison["CISS_All_5_Original"]
    )
    comparison.to_csv(OUT / "russia_exclusion_comparison.csv", float_format="%.6f")

    valid_dates = ciss_four.index
    stress_four = stress_four.loc[valid_dates]
    ciss_four = ciss_four.loc[valid_dates]
    plot_country_stress(stress_four)
    smooth, peaks = detect_peaks(ciss_four, stress_four)
    peaks.to_csv(OUT / "peak_episodes_ex_russia.csv", index=False, float_format="%.6f")
    plot_four_country_peaks(ciss_four, smooth, peaks)
    plot_russia_exclusion_comparison(comparison)

    print(f"Russia-exclusion plots saved in: {OUT}")
    print("Generated files:")
    for path in sorted(OUT.iterdir()):
        print(f"  {path.name}")
    print("\nSensitivity summary (common valid sample):")
    print(f"Mean country stress, all 5: {comparison['Average_Stress_All_5'].mean():.4f}")
    print(f"Mean country stress, excluding Russia: {comparison['Average_Stress_Excluding_Russia'].mean():.4f}")
    print(f"Mean systemic stress, all 5: {comparison['CISS_All_5_Original'].mean():.4f}")
    print(f"Mean systemic stress, excluding Russia: {comparison['CISS_Excluding_Russia_4'].mean():.4f}")
    max_diff = (comparison["CISS_All_5_Original"] - comparison["CISS_All_5_Recomputed"]).abs().max()
    print(f"Five-country reconstruction check (max absolute difference): {max_diff:.3e}")


if __name__ == "__main__":
    main()
