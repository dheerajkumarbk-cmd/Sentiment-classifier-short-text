import pytest
import os
import pandas as pd
from preprocess import clean_text
from predict import predict_sentiment
from sklearn.metrics import accuracy_score
import joblib

def test_clean_text_basic():
    assert clean_text("Hello World!") == "hello world!"
    
def test_clean_text_urls():
    assert clean_text("Check out https://google.com for info.") == "check out for info"
    assert clean_text("Or www.example.org right here") == "or right here"

def test_clean_text_mentions():
    assert clean_text("Hey @user123, how are you?") == "hey how are you?"
    
def test_clean_text_whitespace():
    assert clean_text("This   has    too much   spaces.") == "this has too much spaces"
    
def test_clean_text_punctuation():
    # Only ! and ? should be kept
    assert clean_text("Wait... what?! Okay, fine.") == "wait what?! okay fine"

def test_predict_sentiment_format():
    # Will fail if model.joblib does not exist, assume it's created by train.py before tests run
    if not os.path.exists("model.joblib"):
        pytest.skip("Model not found. Run train.py before running tests.")
    
    res = predict_sentiment("This is an amazing product!")
    assert isinstance(res, dict)
    assert 'label' in res
    assert 'confidence' in res
    assert 'probabilities' in res
    assert res['label'] in ['positive', 'negative', 'neutral']
    
    probs = res['probabilities']
    assert 'positive' in probs
    assert 'negative' in probs
    assert 'neutral' in probs
    
    total_prob = sum(probs.values())
    assert abs(total_prob - 1.0) < 1e-5

def test_model_accuracy():
    if not os.path.exists("model.joblib") or not os.path.exists("data/sentiment_dataset.csv"):
        pytest.skip("Model or dataset not found. Run train.py before running tests.")
        
    model = joblib.load("model.joblib")
    df = pd.read_csv("data/sentiment_dataset.csv")
    df['clean_text'] = df['text'].apply(clean_text)
    
    # We test on the full dataset here just to ensure it exceeds 65% as a baseline check.
    # In a real scenario we'd persist the test set separately to check true test accuracy.
    # However, since the dataset is 300+ items, full dataset accuracy > 65% is a proxy.
    # For strict test set checking, we could split randomly with seed=42 here again.
    
    from sklearn.model_selection import train_test_split
    _, X_test, _, y_test = train_test_split(df['clean_text'], df['label'], test_size=0.2, stratify=df['label'], random_state=42)
    
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    assert acc > 0.65, f"Model test accuracy ({acc:.2f}) is below 0.65 threshold."
