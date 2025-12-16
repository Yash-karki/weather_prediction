import json
from pathlib import Path
import numpy as np


def make_json_serializable(obj):
    """Recursively convert numpy arrays/numbers to JSON-serializable formats."""
    
    if isinstance(obj, np.ndarray):
        return obj.tolist()

    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)

    if isinstance(obj, (np.int32, np.int64)):
        return int(obj)

    if isinstance(obj, list):
        return [make_json_serializable(i) for i in obj]

    if isinstance(obj, dict):
        return {k: make_json_serializable(v) for k, v in obj.items()}

    return obj


def save_model_params(name: str, params: dict):
    """Save model parameters to models/<name>.json"""
    base = Path("models")
    base.mkdir(exist_ok=True)

    serializable = make_json_serializable(params)
    p = base / f"{name}.json"
    p.write_text(json.dumps(serializable, indent=2))
    return str(p)


def load_model_params(name: str):
    """Load model parameters from models/<name>.json"""
    p = Path("models") / f"{name}.json"
    if not p.exists():
        raise FileNotFoundError(f"Model file not found: {p}")

    with p.open("r") as f:
        data = json.load(f)

    return data
