# Handwritten Digit Recognition Using Neural Network

## About the Project

This project is a simple handwritten digit recognition system developed using Python and NumPy. The neural network is trained on the Digits dataset provided by Scikit-learn and learns to recognize digits from 0 to 9.

## Features

* Custom neural network built from scratch using NumPy
* Softmax output layer for digit classification
* Trained on the Scikit-learn Digits dataset
* Tracks loss and accuracy during training
* Predicts handwritten digits from user-provided images
* Visualizes training performance using graphs

## Technologies Used

* Python
* NumPy
* Matplotlib
* Scikit-learn
* PIL (Python Imaging Library)

## Project Files

* `neural_network.py` – Contains the neural network implementation.
* `trains.py` – Trains the neural network and displays performance graphs.
* `predict_digit.py` – Predicts digits from user-provided images.
* `utils.py` – Contains helper functions such as accuracy calculation.

## How to Run the Project

### Train the Model

Run the following command:

`python trains.py`

This will train the neural network and display the loss and accuracy graphs.

### Predict a Digit

Run the following command:

`python predict_digit.py`

Enter the path of a digit image when prompted. The model will predict the digit and display the result.

## How the Model Works

1. The dataset is loaded and normalized.
2. The neural network receives 64 input features representing an 8×8 image.
3. Data passes through a hidden layer using the ReLU activation function.
4. The output layer uses the Softmax function to calculate probabilities for digits 0–9.
5. Backpropagation is used to update weights and improve predictions during training.
6. After training, the model can classify handwritten digits.

## Training Results

During training, the loss gradually decreases while the accuracy increases, showing that the model is learning successfully.

The final model achieves approximately 87% accuracy on the test dataset.

## Learning Outcomes

Through this project, I learned:

* Basics of Neural Networks
* Forward Propagation
* Backpropagation
* Loss Calculation
* Model Training and Evaluation
* Image Classification using Machine Learning

## Conclusion

This project helped me understand how neural networks work internally without using deep learning frameworks. Building the model from scratch provided practical knowledge of machine learning concepts and image classification techniques.
