from pathlib import Path
import numpy as np

def load_dataset():
    """
    Load the fraud transaction dataset.

    Returns:
        X: 13 input features
        y: fraud labels
    """

    project_root = Path(__file__).resolve().parent.parent

    file_path = (
        project_root
        / "data"
        / "ai_engineering_fraud_transactions.csv"
    )

    data = np.loadtxt(
        file_path,
        delimiter=",",
        skiprows=1,
        usecols=range(1, 15)
    )

    X=data[:,:-1]
    y=data[:,-1]

    print("Dataset loaded successfully")

    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("Data type:", X.dtype)
    print("Memory usage:", X.nbytes, "bytes")

    print("Missing values:", np.isnan(X).sum())
    print("Infinite values:", np.isinf(X).sum())

    unique_labels,counts=np.unique(y,return_counts=True)

    for labels, count in zip(unique_labels,counts):
        print(labels," : ",count)

    return X,y