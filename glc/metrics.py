"""Scoring shared by every approach."""

from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from glc.accounts import ACCOUNT_NAMES


def load_split(name):
    return pd.read_csv(Path("data") / f"{name}.csv")


def score(y_true, y_pred):

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=ACCOUNT_NAMES)
    }


def save_preds(approach, df, preds, folder="preds"):
    """Write results/<folder>/<approach>.csv with description, account, pred."""

    folder = Path("results") / folder
    folder.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame({
        "description": df["description"],
        "account": df["account"],
        "pred": preds
    })
    out_df.to_csv(folder / f"{approach}.csv", index=False)