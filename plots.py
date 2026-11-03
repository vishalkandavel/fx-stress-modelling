"""Generate BRICS FX stress plots and a reproducible systemic-peak table.

Run from this project directory with:
    python stress.py
    python ciss.py
    python plots.py

Peak identification is descriptive: a centred 21-observation moving average is
used to find broad local maxima. For each smoothed maximum, the highest daily
index value within +/-15 observations is reported. These centred windows use
future observations and are NOT a real-time trading/forecasting signal.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent

COUNTRIES = ["Brazil", "Russia", "India", "China", "SouthAfrica"]
COLORS = {
    "Brazil": "tab:blue",
    "Russia": "tab:red",
    "India": "tab:green",
    "China": "tab:orange",
    "SouthAfrica": "tab:purple",
}

stress = pd.read_csv(
    ROOT / "BRICS_Country_FX_Stress_ExpandingCDF.csv",
    index_col=0,
    parse_dates=True,
)[COUNTRIES].dropna()

ciss = pd.read_csv(
    ROOT / "BRICS_CISS_FX.csv",
    index_col=0,
    parse_dates=True,
)

# Keep the same common date range for comparisons.
common_index = stress.index.intersection(ciss.index)
stress = stress.loc[common_index]
ciss = ciss.loc[common_index]

# ---------------------------------------------------------------------------
# 1. Country-level stress: daily series + 21-observation moving average
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(5, 1, figsize=(15, 13), sharex=True)
for ax, country in zip(axes, COUNTRIES):
    daily = stress[country]
    smooth = daily.rolling(21, min_periods=10).mean()
    ax.plot(daily.index, daily, color=COLORS[country], linewidth=0.55, alpha=0.30)
    ax.plot(smooth.index, smooth, color=COLORS[country], linewidth=1.25)
    ax.set_ylabel(country)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.25)

axes[-1].set_xlabel("Date")
fig.suptitle(
    "BRICS Country-Level FX Stress: Daily Scores and 21-Observation Averages",
    fontsize=14,
)
fig.tight_layout()
fig.savefig(ROOT / "BRICS_Country_FX_Stress.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------
# 2. Detect broad systemic peaks and produce the episode table
# ---------------------------------------------------------------------------
systemic = ciss["Systemic_FX_Stress"].dropna()
smooth_systemic = systemic.rolling(21, center=True, min_periods=11).mean()
values = smooth_systemic.to_numpy(dtype=float)

# Candidate local maxima of the smoothed index.
candidates = []
for i in range(1, len(values) - 1):
    if (
        np.isfinite(values[i - 1])
        and np.isfinite(values[i])
        and np.isfinite(values[i + 1])
        and values[i] >= values[i - 1]
        and values[i] > values[i + 1]
        and values[i] >= 0.10
    ):
        candidates.append(i)

# Retain the strongest local maxima while enforcing a six-month separation
# (126 observations). This avoids labelling several adjacent wiggles as
# separate episodes. The threshold is a spacing rule, not a causal filter.
selected = []
for i in sorted(candidates, key=lambda j: values[j], reverse=True):
    if all(abs(i - j) >= 126 for j in selected):
        selected.append(i)
    if len(selected) >= 12:
        break

# 60-observation rolling correlations, consistent with ciss.py.
country_corr = stress.rolling(60).corr()
peak_rows = []
for i in selected:
    smooth_date = smooth_systemic.index[i]
    smooth_value = float(smooth_systemic.iloc[i])

    # Find the largest daily observation within +/-15 common observations.
    lo = max(0, i - 15)
    hi = min(len(systemic), i + 16)
    local = systemic.iloc[lo:hi]
    raw_date = local.idxmax()
    raw_value = float(local.max())

    country_values = stress.loc[raw_date]
    corr_matrix = country_corr.loc[raw_date].to_numpy(dtype=float)
    upper_triangle = corr_matrix[np.triu_indices(len(COUNTRIES), k=1)]
    avg_corr = float(np.nanmean(upper_triangle)) if np.isfinite(upper_triangle).any() else np.nan

    row = {
        "Smoothed_Peak_Date": smooth_date.date().isoformat(),
        "Smoothed_21obs_Peak": smooth_value,
        "Daily_Peak_Date": raw_date.date().isoformat(),
        "Daily_Systemic_Peak": raw_value,
        "Average_Country_Stress": float(country_values.mean()),
        "Average_60obs_OffDiagonal_Correlation": avg_corr,
        "Countries_With_Stress_Above_0_8": int((country_values >= 0.8).sum()),
    }
    row.update({f"{country}_Stress": float(country_values[country]) for country in COUNTRIES})
    peak_rows.append(row)

peaks = pd.DataFrame(peak_rows).sort_values(
    "Daily_Systemic_Peak", ascending=False
).reset_index(drop=True)
peaks.to_csv(ROOT / "BRICS_Systemic_Peak_Episodes.csv", index=False, float_format="%.6f")

# Annotated systemic chart. The moving average reduces day-to-day noise;
# labels give the exact dates/values of the strongest daily observations.
fig, ax = plt.subplots(figsize=(16, 7))
ax.plot(
    systemic.index,
    systemic.values,
    color="0.60",
    linewidth=0.55,
    alpha=0.55,
    label="Daily systemic stress",
)
ax.plot(
    smooth_systemic.index,
    smooth_systemic.values,
    color="tab:blue",
    linewidth=1.45,
    label="21-observation centred average",
)

# Historical markers are contextual references, not causal claims.
events = {
    "2007-08-01": "GFC onset",
    "2008-09-15": "Lehman",
    "2010-05-02": "Eurozone / Greek debt",
    "2011-08-01": "Eurozone stress",
    "2015-08-11": "RMB devaluation",
    "2020-03-11": "COVID-19",
    "2022-02-24": "Russia-Ukraine",
}
for date, label in events.items():
    date = pd.Timestamp(date)
    if systemic.index.min() <= date <= systemic.index.max():
        ax.axvline(date, color="tab:red", linestyle="--", linewidth=0.8, alpha=0.35)

# Label the six largest daily peaks; the CSV contains all 12 selected episodes.
for rank, row in peaks.head(6).iterrows():
    date = pd.Timestamp(row["Daily_Peak_Date"])
    value = float(row["Daily_Systemic_Peak"])
    ax.scatter(date, value, s=35, color="black", zorder=5)
    # Alternate label heights to reduce collisions.
    offset = 32 if rank % 2 == 0 else -42
    ax.annotate(
        f"{date:%Y-%m-%d}\n{value:.3f}",
        xy=(date, value),
        xytext=(8, offset),
        textcoords="offset points",
        fontsize=8,
        ha="left",
        va="bottom" if offset > 0 else "top",
        arrowprops={"arrowstyle": "-", "lw": 0.7, "color": "0.25"},
    )

ax.set_title("BRICS Systemic FX Stress: Major Local Peaks")
ax.set_xlabel("Date")
ax.set_ylabel("Systemic FX Stress")
ax.grid(True, alpha=0.25)
ax.legend(loc="upper left")
ax.text(
    0.995,
    0.015,
    "Peak detection: centred 21-observation mean; 126-observation minimum spacing.\n"
    "Centred smoothing is retrospective, not a real-time signal.",
    transform=ax.transAxes,
    ha="right",
    va="bottom",
    fontsize=8,
    color="0.35",
)
fig.tight_layout()
fig.savefig(ROOT / "BRICS_CISS_FX_Peaks.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------
# 3. Event-reference systemic series (kept for the original report workflow)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(systemic.index, systemic, color="black", linewidth=1.0)
for date, label in events.items():
    date = pd.Timestamp(date)
    if systemic.index.min() <= date <= systemic.index.max():
        ax.axvline(date, color="tab:red", linestyle="--", alpha=0.35, linewidth=0.8)
        ax.text(
            date,
            0.97,
            label,
            transform=ax.get_xaxis_transform(),
            rotation=90,
            va="top",
            ha="right",
            fontsize=7,
            alpha=0.8,
        )
ax.set_title("BRICS Systemic FX Stress and Selected Historical Events")
ax.set_xlabel("Date")
ax.set_ylabel("Systemic FX Stress")
ax.grid(True, alpha=0.25)
fig.tight_layout()
fig.savefig(ROOT / "BRICS_CISS_FX_Events.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------
# 4. Average country stress vs systemic stress
# ---------------------------------------------------------------------------
average_stress = stress.mean(axis=1)
comparison = pd.DataFrame(
    {
        "Average_Country_Stress": average_stress,
        "Systemic_FX_Stress": systemic,
    }
).dropna()

fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(
    comparison.index,
    comparison["Average_Country_Stress"],
    color="tab:blue",
    linewidth=0.9,
    alpha=0.7,
    label="Average country stress (linear mean)",
)
ax.plot(
    comparison.index,
    comparison["Systemic_FX_Stress"],
    color="tab:red",
    linewidth=1.0,
    label="Systemic FX stress (quadratic, correlation-adjusted)",
)
ax.set_title("Average Country Stress vs Systemic FX Stress")
ax.set_xlabel("Date")
ax.set_ylabel("Stress")
ax.set_ylim(0, 1)
ax.legend()
ax.grid(True, alpha=0.25)
ax.text(
    0.995,
    0.015,
    "The two lines are different constructions; their levels are not directly comparable.",
    transform=ax.transAxes,
    ha="right",
    va="bottom",
    fontsize=8,
    color="0.35",
)
fig.tight_layout()
fig.savefig(ROOT / "BRICS_Stress_vs_CISS.png", dpi=300, bbox_inches="tight")
plt.close(fig)

print("Generated:")
print("  BRICS_Country_FX_Stress.png")
print("  BRICS_CISS_FX_Events.png")
print("  BRICS_Stress_vs_CISS.png")
print("  BRICS_CISS_FX_Peaks.png")
print("  BRICS_Systemic_Peak_Episodes.csv")
print("\nTop systemic peak episodes:")
cols = [
    "Daily_Peak_Date",
    "Daily_Systemic_Peak",
    "Average_Country_Stress",
    "Average_60obs_OffDiagonal_Correlation",
    "Countries_With_Stress_Above_0_8",
]
print(peaks[cols].head(10).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
