import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from systemic import (COUNTRIES, ROOT, build_index, ewma_correlations,
                      load_stress, rolling_correlations)

OUT = ROOT / "plots_no_russia"
OUT.mkdir(exist_ok=True)

FOUR = [c for c in COUNTRIES if c != "Russia"]


def build(countries, version):
    stress = load_stress(countries)
    correlations = (ewma_correlations(stress) if version == "ewma"
                    else rolling_correlations(stress))
    return build_index(stress, correlations)


def main():
    version = sys.argv[1] if len(sys.argv) > 1 else "ewma"
    for stale in OUT.iterdir():
        if stale.is_file():
            stale.unlink()

    five = build(COUNTRIES, version)
    four = build(FOUR, version)

    comparison = pd.DataFrame({
        "Systemic_all_five": five["Systemic_FX_Stress"],
        "Systemic_ex_Russia": four["Systemic_FX_Stress"],
        "Mean_stress_all_five": five["Average_Country_Stress"],
        "Mean_stress_ex_Russia": four["Average_Country_Stress"],
        "Russia_stress": five["Russia_Stress"],
    }).dropna()
    comparison["Systemic_difference"] = (
        comparison["Systemic_all_five"] - comparison["Systemic_ex_Russia"])
    comparison.to_csv(OUT / "russia_exclusion_comparison.csv", float_format="%.4f")

    fig, axes = plt.subplots(3, 1, figsize=(15, 11), sharex=True,
                             gridspec_kw={"height_ratios": [2, 2, 1]})

    axes[0].plot(comparison.index, comparison["Systemic_all_five"], linewidth=0.9,
                 label="All five BRICS")
    axes[0].plot(comparison.index, comparison["Systemic_ex_Russia"], linewidth=0.9,
                 label="Excluding Russia")
    axes[0].set_title(f"Effect of excluding Russia ({version} version)")
    axes[0].set_ylabel("Systemic FX stress")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(comparison.index, comparison["Russia_stress"], color="tab:red",
                 linewidth=0.7, label="Russia's own stress sub-index")
    axes[1].set_ylabel("Country stress")
    axes[1].set_ylim(0, 1)
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.25)

    axes[2].axhline(0, color="black", linewidth=0.8, alpha=0.7)
    axes[2].plot(comparison.index, comparison["Systemic_difference"],
                 color="tab:purple", linewidth=0.7)
    axes[2].set_ylabel("Difference")
    axes[2].set_xlabel("Date")
    axes[2].grid(True, alpha=0.25)
    axes[2].text(0.995, 0.04, "Above zero: including Russia raises the index.",
                 transform=axes[2].transAxes, ha="right", va="bottom",
                 fontsize=8, color="0.35")

    fig.tight_layout()
    fig.savefig(OUT / "01_russia_exclusion_comparison.png", dpi=250,
                bbox_inches="tight")
    plt.close(fig)

    print(f"Version: {version}")
    print(f"Sample start, five countries:  {five.index.min().date()}")
    print(f"Sample start, four countries:  {four.index.min().date()}")
    print(f"\nMean systemic stress, all five:      "
          f"{comparison['Systemic_all_five'].mean():.4f}")
    print(f"Mean systemic stress, ex Russia:     "
          f"{comparison['Systemic_ex_Russia'].mean():.4f}")
    print(f"Correlation between the two series:  "
          f"{comparison['Systemic_all_five'].corr(comparison['Systemic_ex_Russia']):.3f}")
    print("\n2022 monthly averages")
    monthly = comparison.loc["2022"].resample("ME").mean().round(3)
    print(monthly[["Russia_stress", "Systemic_all_five", "Systemic_ex_Russia"]]
          .to_string())
    print(f"\nSaved outputs in {OUT}")


if __name__ == "__main__":
    main()
