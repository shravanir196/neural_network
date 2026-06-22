import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from neural_network import NeuralNetwork
from utils import accuracy


digits = load_digits()

X = digits.data
y = digits.target

X = X / 16.0


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

nn = NeuralNetwork()

epochs = 300

loss_history = []
accuracy_history = []

for epoch in range(epochs):

    output = nn.forward(X_train)

    loss = nn.compute_loss(y_train, output)

    nn.backward(X_train, y_train)

    pred_train = nn.predict(X_train)

    acc = accuracy(y_train, pred_train)

    loss_history.append(loss)
    accuracy_history.append(acc)

    if epoch % 20 == 0:
        print(
            f"Epoch {epoch} | Loss: {loss:.4f} | Accuracy: {acc:.4f}"
        )


test_pred = nn.predict(X_test)

test_acc = accuracy(y_test, test_pred)

print("\nFinal Test Accuracy:", round(test_acc * 100, 2), "%")


plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(loss_history)
plt.title("Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.subplot(1, 2, 2)
plt.plot(accuracy_history)
plt.title("Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.tight_layout()

plt.savefig("result.png")

plt.show()


plt.figure(figsize=(12, 3))

for i in range(5):

    plt.subplot(1, 5, i + 1)

    plt.imshow(X_test[i].reshape(8, 8), cmap="gray")

    plt.title(f"Pred:{test_pred[i]}")
    plt.axis("off")

plt.show()