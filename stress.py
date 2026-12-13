import bisect
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent

COUNTRIES = ["Brazil", "Russia", "India", "China", "SouthAfrica"]
VOL_WINDOW = 20        # trading days for realised volatility
CMAX_WINDOW = 21       # trading days for the cumulative depreciation measure
PRE_RECURSION = 500    # observations transformed on a fixed sample first


def recursive_cdf(series):
  
    clean = series.dropna()
    if clean.empty:
        return pd.Series(index=series.index, dtype=float)

    values = clean.to_numpy(dtype=float)
    n = len(values)
    out = np.full(n, np.nan)

    head = min(PRE_RECURSION, n)
    out[:head] = rankdata(values[:head], method="average") / head

    history = sorted(values[:head])
    for i in range(head, n):
        x = values[i]
        below = bisect.bisect_left(history, x)
        bisect.insort(history, x)
        at_or_below = bisect.bisect_right(history, x)
        out[i] = 0.5 * (below + at_or_below) / (i + 1)

    return pd.Series(out, index=clean.index).reindex(series.index)


def indicators(rate):
    """The three raw stress indicators for one currency."""
    rate = rate.dropna()
    log_return = np.log(rate / rate.shift(1))
    return pd.DataFrame({
        "AbsReturn": log_return.abs(),
        "Volatility": log_return.rolling(VOL_WINDOW).std(),
        "Depreciation": rate / rate.rolling(CMAX_WINDOW).min() - 1.0,
    })


def main():
    fx = pd.read_csv(ROOT / "BRICS_FX_Raw_Data.csv", index_col=0, parse_dates=True)
    fx = fx[COUNTRIES].sort_index()

    detail = {}
    stress = {}

    # Each country is processed on its own calendar, so one missing quote does
    # not delete the day for everybody and Russia's late start does not
    # truncate the other four.
    for country in COUNTRIES:
        raw = indicators(fx[country])
        cdf = raw.apply(recursive_cdf)

        for name in raw.columns:
            detail[f"{country}_{name}"] = raw[name]
            detail[f"{country}_{name}_CDF"] = cdf[name]

        # Equal weights inside the sub-index: the three indicators are treated
        # as complements, not substitutes.
        stress[country] = cdf.mean(axis=1, skipna=False)

    stress = pd.DataFrame(stress)[COUNTRIES].dropna(how="all")

    pd.DataFrame(detail).to_csv(ROOT / "BRICS_FX_Stress_Indicators.csv")
    stress.to_csv(ROOT / "BRICS_Country_FX_Stress.csv")

    print("Country FX stress sub-indices")
    print(stress.describe().round(3).T)
    print("\nFirst valid observation")
    print(stress.apply(lambda s: s.first_valid_index()))
    print("\nSaved BRICS_Country_FX_Stress.csv and BRICS_FX_Stress_Indicators.csv")


if __name__ == "__main__":
    main()
