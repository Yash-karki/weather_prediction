import pandas as pd
import numpy as np

def load_csv(path):
    df = pd.read_csv(path)

    # Ensure required columns exist
    df = df[["temp", "humidity", "pressure", "label"]]

    # Return features + labels separately
    X = df[["temp", "humidity", "pressure"]].values
    y = df["label"].values

    return X, y

def get_states(path):
    df = pd.read_csv(path)
    return sorted(df["label"].unique())
