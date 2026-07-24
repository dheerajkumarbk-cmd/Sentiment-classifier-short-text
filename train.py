import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from preprocess import clean_text

def train_model(data_path="data/sentiment_dataset.csv", model_path="model.joblib", plot_path="confusion_matrix.png"):
    print(f"Loading dataset from {data_path}...")
    df = pd.read_csv(data_path)
    
    # Clean text
    df['clean_text'] = df['text'].apply(clean_text)
    
    X = df['clean_text']
    y = df['label']
    
    print("Splitting dataset 80/20...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    
    print("Building pipeline...")
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 2), max_features=5000)),
        ('clf', LogisticRegression(multi_class='multinomial', max_iter=1000, random_state=42))
    ])
    
    print("Training model...")
    pipeline.fit(X_train, y_train)
    
    print("Evaluating model...")
    y_pred = pipeline.predict(X_test)
    
    report = classification_report(y_test, y_pred)
    print("\n--- Classification Report ---")
    print(report)
    
    # Save confusion matrix plot
    cm = confusion_matrix(y_test, y_pred, labels=pipeline.classes_)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=pipeline.classes_, yticklabels=pipeline.classes_)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(plot_path)
    print(f"Saved confusion matrix plot to {plot_path}")
    
    # Save model
    joblib.dump(pipeline, model_path)
    print(f"Saved trained model to {model_path}")

if __name__ == "__main__":
    train_model()
