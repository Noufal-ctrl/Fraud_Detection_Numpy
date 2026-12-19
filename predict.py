
from src.data_loader import load_dataset
from src.prediction import predict_new_transactions


def main():

    print("\nLOADING TRANSACTIONS")

    X, y = load_dataset()

    # Select five transactions for demonstration
    new_transactions = X[:5].copy()

    actual_labels = y[:5]

    # Make predictions
    probabilities, predictions = predict_new_transactions(
        new_transactions
    )

    print("\nFRAUD DETECTION RESULTS")

    for i in range(len(predictions)):

        print(f"\nTransaction {i + 1}")

        print(
            "Fraud Probability:",
            round(float(probabilities[i]), 4)
        )

        print(
            "Predicted Label:",
            int(predictions[i])
        )

        print(
            "Actual Label:",
            int(actual_labels[i])
        )


if __name__ == "__main__":
    main()
