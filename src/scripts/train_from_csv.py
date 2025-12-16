import pandas as pd
import numpy as np
import os
from core.markov import WeatherHMM
from core.persistence import save_model_params
from core.utils import load_csv, get_states


def train(csv_path: str = "data/sample_weather.csv"):
    # Find project root = weather_forecast/
    ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    csv_path = os.path.join(ROOT, csv_path)

    print("Using CSV:", csv_path)  # Debug print

    df = pd.read_csv(csv_path, parse_dates=["date"])

    if "label" not in df.columns:
        raise RuntimeError("CSV must include a 'label' column")

    STATES = get_states(csv_path)

    labels = df["label"].tolist()
    obs = df[["temp", "humidity", "pressure"]].to_numpy(dtype=float)

    model = WeatherHMM(STATES)
    model.fit(labels, obs)

    params = {
        "states": STATES,
        "A": model.A,
        "pi": model.pi,
        "means": model.means,
        "covs": model.covs,
    }

    path = save_model_params("latest_model", params)
    print("Saved model to", path)


if __name__ == "__main__":
    train()
