
import numpy as np
def create_features(X):

    transaction_amount = X[:, 2]

    average_spending = X[:, 3]

    merchant_risk = X[:, 6]

    spending_ratio=(transaction_amount/np.maximum(average_spending,1))

    high_risk=(merchant_risk>0.7).astype(float)

    X_engineered=np.column_stack((
        X,
        spending_ratio,
        high_risk
    ))

    return X_engineered