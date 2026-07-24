import joblib
import os
from preprocess import clean_text

# Global cache for the loaded model
_model = None

def load_model(model_path="model.joblib"):
    global _model
    if _model is None:
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}. Please run train.py first.")
        _model = joblib.load(model_path)
    return _model

def predict_sentiment(text: str) -> dict:
    """
    Predicts sentiment for a given text.
    Returns:
    {
        'label': str,
        'confidence': float,
        'probabilities': {'positive': float, 'negative': float, 'neutral': float}
    }
    """
    model = load_model()
    
    cleaned = clean_text(text)
    # Even if empty after cleaning, the vectorizer will output all zeros and model will predict something
    
    # Predict probabilities
    probs = model.predict_proba([cleaned])[0]
    classes = model.classes_
    
    # Map probabilities to classes
    prob_dict = {str(c): float(p) for c, p in zip(classes, probs)}
    
    # Get max confidence and label
    predicted_label = max(prob_dict, key=prob_dict.get)
    confidence = prob_dict[predicted_label]
    
    return {
        'label': predicted_label,
        'confidence': confidence,
        'probabilities': prob_dict
    }
