from systemic import ROOT, load_stress, ewma_correlations, build_index


def main():
    stress = load_stress()
    index = build_index(stress, ewma_correlations(stress))
    index.to_csv(ROOT / "BRICS_CISS_ewma.csv")

    print("Systemic FX stress, EWMA correlations")
    print(index[["Systemic_FX_Stress", "Average_Pairwise_Correlation"]]
          .describe().round(4).T)
    print(f"\nSample: {index.index.min().date()} to {index.index.max().date()}")
    print("Saved BRICS_CISS_ewma.csv")


if __name__ == "__main__":
    main()
