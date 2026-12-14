import pandas as pd
from config import DATA_PATH, TARGET, FEATURES

def load_dataset(path=DATA_PATH):
    """Load the AI4I CSV and check that required columns are present."""
    df = pd.read_csv(path)
    required = FEATURES + [TARGET]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(
            "Dataset is missing required columns: "
            + ", ".join(missing)
            + ". Check that you downloaded the official AI4I 2020 CSV."
        )
    return df

def prepare_xy(df):
    """Return model inputs and target, excluding leakage/identifier columns."""
    X = df[FEATURES].copy()
    y = df[TARGET].astype(int).copy()
    return X, y
