from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"


def main():
    csv_files = sorted(RESULTS_DIR.glob("raw_results_*.csv"))
    if not csv_files:
        print("No results CSV found. Run src.run_experiments first.")
        return

    latest = csv_files[-1]
    df = pd.read_csv(latest)
    print(f"Loaded {latest}")

    df["answer_len"] = df["answer"].str.len()

    print("\nAnswer length stats by prompt version:")
    length_stats = df.groupby("prompt_version")["answer_len"].describe()
    print(length_stats)

    consistency = (
        df.groupby(["prompt_version", "question_id"])["answer_len"]
        .std()
        .reset_index(name="length_std")
    )

    print("\nAverage variation (std) per prompt version:")
    print(consistency.groupby("prompt_version")["length_std"].mean())


if __name__ == "__main__":
    main()