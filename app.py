from flask import Flask, request, jsonify, render_template
import pandas as pd
from transformers import pipeline
import io
import os

# Initialize the Flask application and tell it where to find the HTML templates
app = Flask(__name__, template_folder='templates')

# --- AI Model Loading ---
print("Loading sentiment analysis model... This might take a moment.")
sentiment_classifier = pipeline('sentiment-analysis', model='cardiffnlp/twitter-roberta-base-sentiment-latest')
print("Model loaded successfully! 🚀")

# --- Frontend Serving Route (NEW) ---
@app.route('/')
def home():
    """Serves the main index.html page from the 'templates' folder."""
    return render_template('index.html')

# --- API Endpoints ---
@app.route('/analyze_text', methods=['POST'])
def analyze_text():
    """Analyzes a single piece of text for its sentiment."""
    try:
        data = request.get_json()
        text_to_analyze = data.get('text')
        if not text_to_analyze:
            return jsonify({'error': 'No text provided'}), 400
        
        result = sentiment_classifier(text_to_analyze)
        return jsonify(result[0])

    except Exception as e:
        print(f"Error in /analyze_text: {e}")
        return jsonify({'error': 'An error occurred during analysis.'}), 500

@app.route('/analyze_csv', methods=['POST'])
def analyze_csv():
    """Analyzes a CSV file for sentiment."""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file part'}), 400
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400

        if file and file.filename.endswith('.csv'):
            csv_data = io.StringIO(file.read().decode('utf-8'))
            df = pd.read_csv(csv_data)
            if 'review' not in df.columns:
                return jsonify({'error': "CSV must contain a 'review' column."}), 400

            reviews = df['review'].astype(str).tolist()
            analysis_results = []
            for review in reviews:
                truncated_review = review[:512]
                result = sentiment_classifier(truncated_review)[0]
                # Include the score for more detailed analysis
                analysis_results.append({'review': review, 'sentiment': result})
            
            return jsonify(analysis_results)
        else:
            return jsonify({'error': 'Invalid file type. Please upload a CSV.'}), 400

    except Exception as e:
        print(f"Error in /analyze_csv: {e}")
        return jsonify({'error': 'An error occurred while processing the file.'}), 500

# --- Main Execution ---
if __name__ == '__main__':
    # Check if the templates folder and index.html exist for user-friendliness
    if not os.path.exists('templates/index.html'):
        print("\n--- ERROR ---")
        print("The 'templates/index.html' file was not found.")
        print("Please make sure you have the correct folder structure:")
        print("your_project_folder/")
        print("├── app.py")
        print("└── templates/")
        print("    └── index.html")
        print("---------------\n")
    else:
        app.run(debug=True, port=5001)

