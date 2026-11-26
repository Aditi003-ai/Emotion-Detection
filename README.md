# Facial Emotion Recognition Using CNN

## Project Overview

Facial Emotion Recognition is a deep learning-based computer vision project that classifies visible facial expressions into seven categories using a Convolutional Neural Network (CNN).

This project uses the FER2013 dataset and OpenCV for face detection and real-time webcam-based facial expression classification.

## Objectives

- Build a CNN-based facial expression classification model.
- Recognize seven different facial expression categories.
- Perform real-time face detection using a webcam.
- Evaluate model performance using accuracy, precision, recall and F1-score.
- Visualize classification performance using a confusion matrix.

## Emotion Categories

The model classifies facial expressions into seven categories:

1. Angry
2. Disgust
3. Fear
4. Happy
5. Neutral
6. Sad
7. Surprise

## Technologies Used

- Python
- TensorFlow
- Keras
- OpenCV
- NumPy
- Matplotlib
- Scikit-learn

## Project Structure

```text
Emotion-Detection/
│
├── .vscode/
│
├── fer2013_extracted/
│   ├── train/
│   └── test/
│
├── dataset.py
├── emotion.py
├── evaluation.py
│
├── model.h5
├── training_plot.png
├── confusion_matrix.png
├── evaluation_results.txt
│
├── haarcascade_frontalface_default.xml
│
└── README.md
```

## Model Architecture

The project uses a Convolutional Neural Network (CNN).

The model includes:

- Convolutional layers for feature extraction.
- ReLU activation functions.
- Max Pooling layers for dimensionality reduction.
- Dropout layers to help reduce overfitting.
- Fully Connected Dense layers.
- Softmax output layer for seven-class classification.

### Model Configuration

- Input Image Size: 48 × 48 pixels
- Color Mode: Grayscale
- Number of Classes: 7
- Optimizer: Adam
- Loss Function: Categorical Crossentropy
- Epochs: 50

## Dataset

This project uses the FER2013 (Facial Expression Recognition 2013) dataset.

The dataset contains grayscale facial images categorized into seven expression classes.

The dataset is divided into:

- Training dataset
- Testing dataset

## Model Evaluation Results

The trained CNN model was evaluated using 7,178 test images.

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | 59% |
| Macro Precision | 0.57 |
| Macro Recall | 0.50 |
| Macro F1-Score | 0.51 |
| Weighted F1-Score | 0.58 |

### Emotion-wise F1 Scores

| Emotion | F1-Score |
|---|---:|
| Angry | 0.50 |
| Disgust | 0.16 |
| Fear | 0.31 |
| Happy | 0.82 |
| Neutral | 0.56 |
| Sad | 0.49 |
| Surprise | 0.72 |

These results represent the current model evaluation. Performance may change with future improvements.

## Confusion Matrix

The confusion matrix visualizes the correctly and incorrectly classified facial expressions.

![Confusion Matrix](confusion_matrix.png)

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Aditi003-ai/Emotion-Detection.git
```

### 2. Open the Project Folder

```bash
cd Emotion-Detection
```

### 3. Install Required Libraries

```bash
pip install tensorflow numpy matplotlib scikit-learn opencv-python
```

### 4. Train the Model

```bash
python emotion.py --mode train
```

### 5. Evaluate the Model

```bash
python evaluation.py
```

### 6. Run Real-Time Emotion Detection

```bash
python emotion.py --mode display
```

Make sure the FER2013 dataset, trained model and Haar Cascade XML file are available in the correct project locations.

## Future Improvements

- Improve classification accuracy.
- Experiment with transfer learning using MobileNetV2.
- Compare different deep learning architectures.
- Improve recognition of underperforming expression categories.
- Add model comparison visualizations.
- Explore explainable AI techniques to understand model predictions.

## Limitations

- Model performance depends on image quality, lighting and facial visibility.
- Some facial expressions can be difficult to distinguish.
- The model classifies visible facial expressions; it does not determine a person's actual emotional state.

## Author

**Aditi Verma**

GitHub: https://github.com/Aditi003-ai

---

If you find this project interesting, feel free to explore the repository.
