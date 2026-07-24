from flask import Flask, render_template, request, jsonify
from predict import predict_sentiment
import os

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({'error': 'No text provided'}), 400
    
    text = data['text']
    if not text.strip():
        return jsonify({'error': 'Empty text'}), 400
        
    try:
        result = predict_sentiment(text)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Ensure model is available before starting, mostly handled by predict.py throwing FileNotFoundError
    app.run(debug=True, host='0.0.0.0', port=5050)
