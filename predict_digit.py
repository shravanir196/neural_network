import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from neural_network import NeuralNetwork


# Train the model first
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

digits = load_digits()

X = digits.data / 16.0
y = digits.target

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

nn = NeuralNetwork()

for epoch in range(300):

    output = nn.forward(X_train)

    nn.backward(X_train, y_train)


# User image input
image_path = input("Enter image path: ").strip().replace('"', '')
# Open image
img = Image.open(image_path).convert("L")

# Resize to 8x8
img = img.resize((8, 8))

# Convert to numpy array
img_array = np.array(img)

# Invert colors (important)
img_array = 255 - img_array

# Normalize
img_array = img_array / 255.0

# Flatten into 64 features
img_array = img_array.reshape(1, 64)

# Predict
prediction = nn.predict(img_array)

print("\nPredicted Digit:", prediction[0])

# Show image
plt.imshow(img_array.reshape(8, 8), cmap="gray")
plt.title(f"Predicted: {prediction[0]}")
plt.axis("off")
plt.show()