import argparse
import sys
import pandas as pd
from predict import predict_sentiment

def main():
    parser = argparse.ArgumentParser(description="Sentiment Classifier CLI")
    parser.add_argument('--text', type=str, help="Single short text to classify")
    parser.add_argument('--file', type=str, help="Text file with one sentence per line to batch classify")
    
    args = parser.parse_args()
    
    if not args.text and not args.file:
        parser.print_help()
        sys.exit(1)
        
    if args.text:
        try:
            result = predict_sentiment(args.text)
            print(f"Text: {args.text}")
            print(f"Label: {result['label'].upper()}")
            print(f"Confidence: {result['confidence']:.4f}")
            print(f"Probabilities: {result['probabilities']}")
        except Exception as e:
            print(f"Error: {e}")
            sys.exit(1)
            
    if args.file:
        try:
            with open(args.file, 'r', encoding='utf-8') as f:
                lines = [line.strip() for line in f if line.strip()]
            
            results = []
            for line in lines:
                res = predict_sentiment(line)
                results.append({
                    'text': line,
                    'predicted_label': res['label'],
                    'confidence': res['confidence']
                })
            
            df = pd.DataFrame(results)
            output_file = 'predictions.csv'
            df.to_csv(output_file, index=False)
            print(f"Processed {len(lines)} lines. Results saved to {output_file}")
            
        except Exception as e:
            print(f"Error processing file: {e}")
            sys.exit(1)

if __name__ == "__main__":
    main()
