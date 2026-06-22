import numpy as np


class NeuralNetwork:

    def __init__(self, input_size=64, hidden_size=32, output_size=10):

        self.W1 = np.random.randn(input_size, hidden_size) * 0.01
        self.b1 = np.zeros((1, hidden_size))

        self.W2 = np.random.randn(hidden_size, output_size) * 0.01
        self.b2 = np.zeros((1, output_size))

    def relu(self, x):
        return np.maximum(0, x)

    def relu_derivative(self, x):
        return (x > 0).astype(float)

    def softmax(self, x):
        exp = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp / np.sum(exp, axis=1, keepdims=True)

    def forward(self, X):

        self.Z1 = np.dot(X, self.W1) + self.b1
        self.A1 = self.relu(self.Z1)

        self.Z2 = np.dot(self.A1, self.W2) + self.b2
        self.A2 = self.softmax(self.Z2)

        return self.A2

    def compute_loss(self, y_true, y_pred):

        m = y_true.shape[0]

        y_one_hot = np.zeros((m, 10))
        y_one_hot[np.arange(m), y_true] = 1

        loss = -np.sum(y_one_hot * np.log(y_pred + 1e-8)) / m

        return loss

    def backward(self, X, y_true, learning_rate=0.1):

        m = X.shape[0]

        y_one_hot = np.zeros((m, 10))
        y_one_hot[np.arange(m), y_true] = 1

        dZ2 = self.A2 - y_one_hot

        dW2 = np.dot(self.A1.T, dZ2) / m
        db2 = np.sum(dZ2, axis=0, keepdims=True) / m

        dA1 = np.dot(dZ2, self.W2.T)
        dZ1 = dA1 * self.relu_derivative(self.Z1)

        dW1 = np.dot(X.T, dZ1) / m
        db1 = np.sum(dZ1, axis=0, keepdims=True) / m

        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1

        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2

    def predict(self, X):

        output = self.forward(X)

        return np.argmax(output, axis=1)