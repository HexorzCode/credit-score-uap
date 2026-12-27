"""Download Kaggle credit-score-classification dataset into data/."""

from pathlib import Path
import shutil
import kagglehub
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
DATASET_SLUG = "parisrohan/credit-score-classification"


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading dataset '{DATASET_SLUG}' via kagglehub...")
    cached_path = Path(kagglehub.dataset_download(DATASET_SLUG))
    print(f"Cached path: {cached_path}")

    train_src = cached_path / "train.csv"
    if not train_src.exists():
        matches = list(cached_path.rglob("train.csv"))
        if not matches:
            raise FileNotFoundError(f"train.csv not found inside {cached_path}")
        train_src = matches[0]

    train_dst = DATA_DIR / "train.csv"
    shutil.copy2(train_src, train_dst)
    print(f"Copied train.csv -> {train_dst}")

    test_matches = list(cached_path.rglob("test.csv"))
    if test_matches:
        test_dst = DATA_DIR / "test.csv"
        shutil.copy2(test_matches[0], test_dst)
        print(f"Copied test.csv -> {test_dst}")

    df = pd.read_csv(train_dst, low_memory=False)
    print("\n=== DATASET VERIFICATION ===")
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Columns ({len(df.columns)}): {list(df.columns)}")
    if "Credit_Score" in df.columns:
        print("\nCredit_Score distribution:")
        vc = df["Credit_Score"].value_counts(dropna=False)
        for k, v in vc.items():
            print(f"  {k}: {v:,} ({v / len(df) * 100:.2f}%)")
    if "Customer_ID" in df.columns:
        print(f"\nUnique Customer_ID: {df['Customer_ID'].nunique():,}")


if __name__ == "__main__":
    main()
