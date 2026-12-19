
import numpy as np
from pathlib import Path

from src.feature_engineering import create_features
from src.model import sigmoid


def predict_new_transactions(X_new):

    project_root = Path(__file__).resolve().parent.parent

    model_path = project_root / "models" / "fraud_model.npz"

    saved_model = np.load(model_path)

    weights = saved_model["weights"]
    bias = saved_model["bias"]

    medians = saved_model["medians"]
    mean = saved_model["mean"]
    std = saved_model["std"]

    # Ensure a two-dimensional input
    X_new = np.asarray(X_new, dtype=float)

    if X_new.ndim == 1:
        X_new = X_new.reshape(1, -1)

    if X_new.shape[1] != 13:
        raise ValueError(
            "Each transaction must contain exactly 13 features."
        )

    # Handle missing values using training medians
    rows, cols = np.where(np.isnan(X_new))

    X_new[rows, cols] = medians[cols]

    # Feature engineering
    X_engineered = create_features(X_new)

    # Standardize using training statistics
    X_scaled = (X_engineered - mean) / std

    # Calculate probabilities
    probabilities = sigmoid(X_scaled @ weights + bias)

    # Convert probabilities into predictions
    predictions = (probabilities >= 0.5).astype(int)

    return probabilities, predictions
