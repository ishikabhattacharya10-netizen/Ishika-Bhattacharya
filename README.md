# COVID-19 Chest X-Ray Classification Using Deep Learning

## Introduction

This project uses Deep Learning and a Convolutional Neural Network (CNN) to classify chest X-ray images into different categories.

The project demonstrates how medical images can be processed and classified using a CNN model.

> *Disclaimer:* This project is created for educational purposes only. It is not intended for medical diagnosis or clinical decision-making.

---

## Objective

The main objectives of this project are:

- To understand image classification using Deep Learning.
- To build a CNN model for chest X-ray classification.
- To train the model using a real X-ray image dataset.
- To evaluate the performance of the trained model.
- To visualize the training results.

---

## Dataset

The project uses a chest X-ray image dataset containing different categories of X-ray images.

The images are divided into training and validation data.

The dataset is used only for educational and machine-learning purposes.

---

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

---

## Deep Learning Model

A Convolutional Neural Network (CNN) is used for image classification.

The CNN learns important visual patterns from chest X-ray images and uses these patterns to classify the images.

### Main CNN Components

1. Convolutional Layers
2. ReLU Activation
3. Pooling Layers
4. Flatten Layer
5. Dense Layers
6. Output Layer

---

## Methodology

The project follows these steps:

1. Collect the chest X-ray dataset.
2. Organize the images into classes.
3. Load and preprocess the images.
4. Resize the images to the required dimensions.
5. Normalize the image pixel values.
6. Create the CNN model.
7. Train the model using the training dataset.
8. Validate the model using validation data.
9. Calculate training and validation accuracy.
10. Visualize the training results.

---

## Model Training

The CNN model was trained for 10 epochs.

The training process generated approximately:

- Training Accuracy: *98%*
- Validation Accuracy: *96%*

The exact results may vary depending on the dataset split, preprocessing, and training environment.

---

## Results

The project generates a training accuracy graph showing the change in model accuracy across the training epochs.

### Training Accuracy

![Training Accuracy](./Result/training_accuracy.png)

The graph shows the training and validation accuracy during the CNN training process.

---

## Project Structure

```text
COVID19-CNN-Detection
│
├── Dataset
│
├── Model
│
├── Result
│   └── training_accuracy.png
│
├── .venv
│
├── COVID19_CNN_Detection.py
│
└── README.md