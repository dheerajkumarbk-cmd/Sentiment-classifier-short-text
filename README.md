# Sentiment Classifier for Short Texts

A lightweight, fast, and completely offline sentiment classifier designed for short texts such as tweets, product reviews, or casual comments. It predicts whether a text is **Positive**, **Negative**, or **Neutral** using a TF-IDF and Logistic Regression model, built natively in Python using scikit-learn.

## Features

- **High Speed & Low Resource**: Built on traditional ML (TF-IDF + Logistic Regression). No GPU required.
- **Fully Offline**: Data, model, and web UI are completely bundled and processed locally. No external APIs used.
- **Robust Preprocessing**: Cleans input data by stripping URLs, mentions, keeping essential punctuation, and lowercasing for consistent predictions.
- **Web UI & CLI**: Easy-to-use Command Line Interface for single/batch processing, and a beautiful Flask-based web interface for live interactive demos.

## Model Choice

This project uses `TfidfVectorizer` (unigrams and bigrams) mapped to a multi-class `LogisticRegression` model.
This is an excellent lightweight baseline for text classification because:
- **Fast Training and Inference**: Takes only seconds to train, milliseconds to evaluate.
- **Explainable & Predictable**: Simple linear mapping from vocabulary features to output probabilities.
- **Highly Accurate on Small Datasets**: Neural networks often overfit tiny datasets (300+ items). Traditional ML handles this reliably.

## Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

## Usage

### 1. Training the Model
Before you can run predictions, you need to generate the dataset and train the model.
```bash
# Generate the balanced dataset
python generate_dataset.py

# Train the model, generate model.joblib and confusion_matrix.png
python train.py
```
*Note: This will output the accuracy and F1 score per class (expect a high accuracy baseline with this synthetic dataset).*

### 2. Command Line Interface
Classify a single sentence:
```bash
python cli.py --text "This project is fantastic!"
```

Classify a batch file (one sentence per line):
```bash
python cli.py --file texts.txt
# Outputs to predictions.csv
```

### 3. Web UI Demo
Start the local Flask application:
```bash
python app.py
```
Open `http://127.0.0.1:5000` in your web browser.

## Testing
To run the automated tests (verifying model accuracy, preprocessing logic, and expected inference behavior):
```bash
pytest test_model.py
```

## Limitations
- **Small Dataset**: The model is trained on a small, synthetic dataset (~300 samples). While it generalizes fairly well for basic sentences, its vocabulary scope is restricted.
- **Not a LLM**: This model does not understand deep linguistic context or sarcasm as well as a large pre-trained transformer model (e.g., BERT or RoBERTa). It relies on term presence and combinations (bigrams).
