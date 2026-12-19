
import numpy as np


def evaluate_model(y_true, y_pred):

    # Confusion matrix
    tp = np.sum((y_true == 1) & (y_pred == 1))

    tn = np.sum((y_true == 0) & (y_pred == 0))

    fp = np.sum((y_true == 0) & (y_pred == 1))

    fn = np.sum((y_true == 1) & (y_pred == 0))

    # Evaluation metrics
    accuracy = (tp + tn) / len(y_true)

    precision = tp / (tp + fp + 1e-9)

    recall = tp / (tp + fn + 1e-9)

    f1 = (
        2 * precision * recall
        /
        (precision + recall + 1e-9)
    )

    print("\nCONFUSION MATRIX")

    print("True Positive:", tp)
    print("True Negative:", tn)
    print("False Positive:", fp)
    print("False Negative:", fn)

    print("\nMODEL PERFORMANCE")

    print("Accuracy:", round(accuracy, 4))

    print("Precision:", round(precision, 4))

    print("Recall:", round(recall, 4))

    print("F1 Score:", round(f1, 4))

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


def compare_thresholds(y_true, probabilities):

    print("\nTHRESHOLD COMPARISON")

    for threshold in [0.3, 0.5, 0.7]:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tp = np.sum(
            (y_true == 1) & (predictions == 1)
        )

        fp = np.sum(
            (y_true == 0) & (predictions == 1)
        )

        fn = np.sum(
            (y_true == 1) & (predictions == 0)
        )

        precision = tp / (tp + fp + 1e-9)

        recall = tp / (tp + fn + 1e-9)

        f1 = (
            2 * precision * recall
            /
            (precision + recall + 1e-9)
        )

        print(
            f"Threshold {threshold}: "
            f"Precision={precision:.4f}, "
            f"Recall={recall:.4f}, "
            f"F1={f1:.4f}"
        )
