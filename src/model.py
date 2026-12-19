import numpy as np

def sigmoid(z):

    z=np.clip(z,-500,500)

    return 1/(1+np.exp(-z))

def binary_cross_entropy(y, probabilities):

    epsilon = 1e-9

    probabilities = np.clip(
        probabilities,
        epsilon,
        1 - epsilon
    )

    loss = -np.mean(
        y * np.log(probabilities)
        +
        (1 - y) * np.log(1 - probabilities)
    )

    return loss

class LogisticRegression:

    def __init__(self, learning_rate=0.01, epochs=1000):

        self.learning_rate = learning_rate
        self.epochs = epochs

        self.weights = None
        self.bias = 0

    def fit(self, X, y):

        samples, features = X.shape
        self.weights = np.zeros(features)
        self.bias = 0

        for epoch in range(self.epochs):

            linear_output = X @ self.weights + self.bias

            predictions = sigmoid(linear_output)

            dw = (X.T @ (predictions - y)) / samples

            db = np.mean(predictions - y)

            self.weights -= self.learning_rate * dw

            self.bias -= self.learning_rate * db

            
            if epoch % 100 == 0:

                loss = binary_cross_entropy(
                    y,
                    predictions
                )

                print(
                    f"Epoch {epoch}: Loss = {loss:.6f}"
                )

        return self

    def predict_proba(self, X):

        linear_output = X @ self.weights + self.bias

        return sigmoid(linear_output)

    def predict(self, X, threshold=0.5):

        probabilities = self.predict_proba(X)

        return (probabilities >= threshold).astype(int)
