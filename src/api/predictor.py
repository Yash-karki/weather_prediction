import numpy as np
from typing import List, Dict
from core.persistence import load_model_params
from core.markov import WeatherHMM


# Load model from models/latest_model.json (handled internally by persistence)
MODEL_NAME = "latest_model"


def load_model() -> WeatherHMM:
    params = load_model_params(MODEL_NAME)

    states = params["states"]
    A = np.array(params["A"], dtype=float)
    pi = np.array(params["pi"], dtype=float)
    means = np.array(params["means"], dtype=float)
    covs = [np.array(c, dtype=float) for c in params["covs"]]

    # Initialize model with states
    model = WeatherHMM(states)

    # Overwrite learned parameters
    model.A = A
    model.pi = pi
    model.means = means
    model.covs = covs

    return model


def sequence_to_array(seq: List[dict]) -> np.ndarray:
    """Convert input observation list into array for prediction"""
    return np.array([[s["temp"], s["humidity"], s["pressure"]] for s in seq], dtype=float)


def predict_from_latest(seq: List[Dict]) -> Dict:
    """Predict next weather state based on last observation."""
    model = load_model()

    if not seq:
        # No input — use prior distribution
        return {
            "next_probs": {s: float(p) for s, p in zip(model.states, model.pi)},
            "note": "no input seq; using prior"
        }

    # Last observation
    last = seq[-1]
    obs_vector = np.array([last["temp"], last["humidity"], last["pressure"]], dtype=float)

    # Compute emission likelihood
    ll = model.emission_log_likelihood(obs_vector)
    idx = int(np.argmax(ll))
    last_state = model.states[idx]

    # Predict next distribution
    next_probs = model.predict_next(last_state)

    return {
        "next_probs": next_probs,
        "note": f"conditioned on last_state={last_state}"
    }
