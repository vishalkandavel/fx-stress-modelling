from systemic import ROOT, load_stress, rolling_correlations, build_index


def main():
    stress = load_stress()
    index = build_index(stress, rolling_correlations(stress))
    index.to_csv(ROOT / "BRICS_CISS_corr.csv")

    print("Systemic FX stress, rolling-window correlations")
    print(index[["Systemic_FX_Stress", "Average_Pairwise_Correlation"]]
          .describe().round(4).T)
    print(f"\nSample: {index.index.min().date()} to {index.index.max().date()}")
    print("Saved BRICS_CISS_corr.csv")


if __name__ == "__main__":
    main()
