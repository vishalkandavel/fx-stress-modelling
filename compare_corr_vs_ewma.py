from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "plots_comparison"
OUT.mkdir(exist_ok=True)

EVENTS = {
    "2008 Lehman / GFC":        ("2008-09-01", "2008-12-31"),
    "2010 Greek debt":          ("2010-04-15", "2010-07-15"),
    "2011 Eurozone / EM selloff": ("2011-08-01", "2011-12-31"),
    "2013 Taper tantrum":       ("2013-05-20", "2013-09-30"),
    "2014 Ruble and oil":       ("2014-10-01", "2015-02-28"),
    "2015 RMB devaluation":     ("2015-08-01", "2015-10-31"),
    "2016 Brexit vote":         ("2016-06-20", "2016-07-31"),
    "2018 Turkey / Argentina":  ("2018-05-01", "2018-09-30"),
    "2020 COVID-19":            ("2020-02-20", "2020-05-31"),
    "2022 Russia-Ukraine":      ("2022-02-24", "2022-06-30"),
}


def load(name):
    series = pd.read_csv(ROOT / f"BRICS_CISS_{name}.csv", index_col=0,
                         parse_dates=True)["Systemic_FX_Stress"]
    return series.sort_index()


def event_table(indices):
    rows = []
    for label, (start, end) in EVENTS.items():
        row = {"Event": label, "Window": f"{start} to {end}"}
        for name, series in indices.items():
            window = series.loc[start:end]
            if window.empty:
                row[f"{name}_peak"] = row[f"{name}_pctile"] = float("nan")
                continue
            peak = window.max()
            row[f"{name}_peak"] = peak
            # Where that peak sits in the index's own full-sample distribution.
            row[f"{name}_pctile"] = 100.0 * (series <= peak).mean()
        rows.append(row)
    table = pd.DataFrame(rows)
    table["Percentile_gap_ewma_minus_corr"] = (
        table["ewma_pctile"] - table["corr_pctile"])
    return table


def top_episodes(indices, n=10):
    frames = []
    for name, series in indices.items():
        monthly = series.resample("ME").mean().sort_values(ascending=False).head(n)
        frames.append(pd.DataFrame({
            "Rank": range(1, len(monthly) + 1),
            "Version": name,
            "Month": monthly.index.strftime("%Y-%m"),
            "Monthly_mean": monthly.to_numpy().round(4),
        }))
    return pd.concat(frames, ignore_index=True)


def plot(indices):
    fig, axes = plt.subplots(2, 1, figsize=(15, 9), sharex=True)
    for ax, (name, series) in zip(axes, indices.items()):
        ax.plot(series.index, series.to_numpy(), color="black", linewidth=0.7)
        for label, (start, end) in EVENTS.items():
            ax.axvspan(pd.Timestamp(start), pd.Timestamp(end),
                       color="tab:red", alpha=0.12, linewidth=0)
        ax.set_ylabel(f"{name} version")
        ax.grid(True, alpha=0.25)
    axes[0].set_title("Systemic BRICS FX stress: rolling-window versus EWMA "
                      "correlations (shaded bands are the event windows)")
    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(OUT / "comparison_corr_vs_ewma.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


def main():
    indices = {"corr": load("corr"), "ewma": load("ewma")}

    events = event_table(indices)
    episodes = top_episodes(indices)
    events.to_csv(OUT / "comparison_event_scores.csv", index=False,
                  float_format="%.3f")
    episodes.to_csv(OUT / "comparison_top_episodes.csv", index=False)
    plot(indices)

    pd.set_option("display.width", 160)
    print("Event peaks, as a percentile of each version's own distribution\n")
    print(events[["Event", "corr_peak", "corr_pctile", "ewma_peak",
                  "ewma_pctile", "Percentile_gap_ewma_minus_corr"]]
          .to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    print("\n\nWorst ten months under each version\n")
    wide = episodes.pivot(index="Rank", columns="Version",
                          values=["Month", "Monthly_mean"])
    print(wide.to_string())

    joint = pd.concat(indices, axis=1, sort=False).dropna()
    print(f"\nLevel correlation between the two versions: "
          f"{joint['corr'].corr(joint['ewma']):.3f}")
    print(f"Rank correlation: "
          f"{joint['corr'].corr(joint['ewma'], method='spearman'):.3f}")
    print(f"\nSaved outputs in {OUT}")


if __name__ == "__main__":
    main()
