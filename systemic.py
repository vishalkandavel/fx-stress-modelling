from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent

COUNTRIES = ["Brazil", "Russia", "India", "China", "SouthAfrica"]
CORR_WINDOW = 60       # trading days, for the rolling-window method
LAMBDA = 0.93          # decay factor for the EWMA method, Hollo section 3.4
PRE_RECURSION = 500    # observations used to initialise the EWMA recursion


def load_stress(countries=COUNTRIES):
    stress = pd.read_csv(ROOT / "BRICS_Country_FX_Stress.csv",
                         index_col=0, parse_dates=True)
    return stress[list(countries)].dropna().sort_index()


def rolling_correlations(stress, window=CORR_WINDOW):
  
    n = stress.shape[1]
    panel = stress.rolling(window).corr()
    out = np.full((len(stress), n, n), np.nan)
    for i, date in enumerate(stress.index):
        block = panel.loc[date].to_numpy(dtype=float)
        if block.shape == (n, n) and np.isfinite(block).all():
            out[i] = block
    return out


def ewma_correlations(stress, lam=LAMBDA, pre=PRE_RECURSION):
  
    x = stress.to_numpy(dtype=float) - 0.5
    T, n = x.shape
    head = min(pre, T)

    cov = (x[:head].T @ x[:head]) / head          # initialisation
    out = np.empty((T, n, n))

    for t in range(T):
        cov = lam * cov + (1.0 - lam) * np.outer(x[t], x[t])
        sd = np.sqrt(np.diag(cov))
        corr = cov / np.outer(sd, sd)
        np.fill_diagonal(corr, 1.0)
        out[t] = np.clip(corr, -1.0, 1.0)
    return out


def build_index(stress, correlations, weights=None):
    
    n = stress.shape[1]
    w = np.ones(n) / n if weights is None else np.asarray(weights, float)
    w = w / w.sum()

    ws = stress.to_numpy(dtype=float) * w                 # the vector w o s_t
    variance_equivalent = np.einsum("ti,tij,tj->t", ws, correlations, ws)
    perfect_correlation = ws.sum(axis=1) ** 2             # upper bound, all corr = 1
    upper = np.triu_indices(n, k=1)
    average_corr = correlations[:, upper[0], upper[1]].mean(axis=1)

    result = pd.DataFrame({
        "Systemic_FX_Stress": variance_equivalent,
        "Systemic_FX_Stress_VolEquivalent": np.sqrt(variance_equivalent),
        "Average_Country_Stress": stress.mean(axis=1).to_numpy(),
        "Perfect_Correlation_Benchmark": perfect_correlation,
        "Correlation_Contribution": variance_equivalent - perfect_correlation,
        "Average_Pairwise_Correlation": average_corr,
    }, index=stress.index)

    return result.join(stress.add_suffix("_Stress")).dropna(
        subset=["Systemic_FX_Stress"])
