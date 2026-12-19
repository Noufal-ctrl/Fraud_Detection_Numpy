
import numpy as np
from pathlib import Path

from src.data_loader import load_dataset

from src.preprocessing import (
    train_test_split,
    handle_missing_values,
    standardize
)

from src.feature_engineering import create_features

from src.model import LogisticRegression

from src.evaluation import (
    evaluate_model,
    compare_thresholds
)


def main():

    # Step 1: Load dataset
    print("\nSTEP 1: LOADING DATASET")

    X, y = load_dataset()

    # Step 2: Split dataset
    print("\nSTEP 2: TRAIN-TEST SPLIT")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    print("Training features:", X_train.shape)
    print("Testing features:", X_test.shape)

    # Step 3: Handle missing values
    print("\nSTEP 3: HANDLING MISSING VALUES")

    X_train, X_test, medians = handle_missing_values(
        X_train,
        X_test
    )

    print("Missing values handled")

    # Step 4: Feature engineering
    print("\nSTEP 4: FEATURE ENGINEERING")

    X_train = create_features(X_train)
    X_test = create_features(X_test)

    print("Training features:", X_train.shape)
    print("Testing features:", X_test.shape)

    # Step 5: Standardization
    print("\nSTEP 5: FEATURE SCALING")

    X_train_scaled, X_test_scaled, mean, std = standardize(
        X_train,
        X_test
    )

    print("Feature scaling completed")

    # Step 6: Train Logistic Regression
    print("\nSTEP 6: MODEL TRAINING")

    model = LogisticRegression(
        learning_rate=0.01,
        epochs=1000
    )

    model.fit(X_train_scaled, y_train)

    # Step 7: Model evaluation
    print("\nSTEP 7: MODEL EVALUATION")

    probabilities = model.predict_proba(X_test_scaled)

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    evaluate_model(y_test, predictions)

    # Step 8: Compare classification thresholds
    compare_thresholds(y_test, probabilities)

    # Step 9: Save trained model and preprocessing information
    print("\nSTEP 8: SAVING MODEL")

    project_root = Path(__file__).resolve().parent

    model_path = project_root / "models" / "fraud_model.npz"

    np.savez(
        model_path,
        weights=model.weights,
        bias=np.array(model.bias),
        medians=medians,
        mean=mean,
        std=std
    )

    print("Model saved successfully:", model_path)


if __name__ == "__main__":
    main()
