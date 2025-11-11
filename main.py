from flask import Flask, request, jsonify, render_template_string
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import re
import time
import os
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Global variables to store model and tokenizer
model = None
tokenizer = None
device = None

def initialize_model():
    """Initialize the DistilBERT model and tokenizer"""
    global model, tokenizer, device
    
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {device}")
        
        print("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained("./distilbert_tokenizer")
        
        print("Loading DistilBERT model...")
        model = AutoModelForSequenceClassification.from_pretrained("./distilbert_model")
        model.to(device)
        model.eval()
        
        print("Model and tokenizer loaded successfully!")
        return True
        
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        return False

def preprocess_text(text):
    """Clean and preprocess text for prediction"""
    if not text or not text.strip():
        return ""
    
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|<.*?>", " ", text)
    text = re.sub(r"[^\w\s.,!?;:]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    
    return text

def predict_gender(text, max_length=512):
    """Predict gender from text using DistilBERT model"""
    try:
        processed_text = preprocess_text(text)
        
        if not processed_text:
            return {
                'error': 'Text is empty after preprocessing',
                'gender': 'Unknown',
                'confidence': 0.0
            }
        
        encoding = tokenizer(
            processed_text,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt"
        )
        
        input_ids = encoding["input_ids"].to(device)
        attention_mask = encoding["attention_mask"].to(device)
        
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=-1)
            predicted_class = torch.argmax(probabilities, dim=-1).item()
            confidence = probabilities[0][predicted_class].item()
        
        gender_mapping = {0: 'Female', 1: 'Male'}
        predicted_gender = gender_mapping.get(predicted_class, 'Unknown')
        
        return {
            'gender': predicted_gender,
            'confidence': float(confidence),
            'probabilities': {
                'female': float(probabilities[0][0]),
                'male': float(probabilities[0][1])
            }
        }
        
    except Exception as e:
        print(f"Prediction error: {str(e)}")
        return {
            'error': str(e),
            'gender': 'Unknown',
            'confidence': 0.0
        }

def calculate_text_stats(text):
    """Calculate basic text statistics"""
    words = text.split()
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    return {
        'word_count': len(words),
        'sentence_count': len(sentences),
        'avg_words_per_sentence': len(words) / max(len(sentences), 1),
        'character_count': len(text)
    }

@app.route('/')
def index():
    """Serve the main HTML page"""
    # Read the HTML file content
    try:
        with open('index.html', 'r', encoding='utf-8') as f:
            html_content = f.read()
        return html_content
    except FileNotFoundError:
        return """
        <!DOCTYPE html>
        <html>
        <head>
            <title>Author Gender Prediction</title>
        </head>
        <body>
            <h1>Error: index.html not found</h1>
            <p>Please make sure your HTML file is named 'index.html' and is in the same directory as this Flask app.</p>
        </body>
        </html>
        """

@app.route('/api/predict', methods=['POST'])
def predict():
    """API endpoint for gender prediction"""
    start_time = time.time()
    
    try:
        # Check if model is loaded
        if model is None or tokenizer is None:
            return jsonify({
                'success': False,
                'error': 'Model not loaded. Please restart the server.',
                'gender': 'Unknown',
                'confidence': 0.0
            }), 500
        
        # Get text from request
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({
                'success': False,
                'error': 'No text provided in request',
                'gender': 'Unknown',
                'confidence': 0.0
            }), 400
        
        text = data['text'].strip()
        
        if not text:
            return jsonify({
                'success': False,
                'error': 'Empty text provided',
                'gender': 'Unknown',
                'confidence': 0.0
            }), 400
        
        if len(text) < 10:
            return jsonify({
                'success': False,
                'error': 'Text too short for reliable prediction (minimum 10 characters)',
                'gender': 'Unknown',
                'confidence': 0.0
            }), 400
        
        # Make prediction
        prediction_result = predict_gender(text)
        
        # Calculate text statistics
        text_stats = calculate_text_stats(text)
        
        # Calculate processing time
        processing_time = time.time() - start_time
        
        # Check for prediction errors
        if 'error' in prediction_result:
            return jsonify({
                'success': False,
                'error': prediction_result['error'],
                'gender': 'Unknown',
                'confidence': 0.0
            }), 500
        
        # Prepare response
        response = {
            'success': True,
            'gender': prediction_result['gender'],
            'confidence': round(prediction_result['confidence'] * 100, 1),  # Convert to percentage
            'probabilities': {
                'female': round(prediction_result['probabilities']['female'] * 100, 1),
                'male': round(prediction_result['probabilities']['male'] * 100, 1)
            },
            'statistics': {
                'word_count': text_stats['word_count'],
                'sentence_count': text_stats['sentence_count'],
                'character_count': text_stats['character_count'],
                'avg_words_per_sentence': round(text_stats['avg_words_per_sentence'], 1)
            },
            'processing_time': round(processing_time, 2),
        }
        
        return jsonify(response)
        
    except Exception as e:
        print(f"API Error: {str(e)}")
        return jsonify({
            'success': False,
            'error': f'Internal server error: {str(e)}',
            'gender': 'Unknown',
            'confidence': 0.0
        }), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    model_status = "loaded" if (model is not None and tokenizer is not None) else "not loaded"
    
    return jsonify({
        'status': 'healthy',
        'model_status': model_status,
        'device': str(device) if device else 'not set'
    })

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({
        'success': False,
        'error': 'Endpoint not found'
    }), 404

@app.errorhandler(405)
def method_not_allowed(error):
    """Handle 405 errors"""
    return jsonify({
        'success': False,
        'error': 'Method not allowed'
    }), 405

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    return jsonify({
        'success': False,
        'error': 'Internal server error'
    }), 500

if __name__ == '__main__':
    print("="*60)
    print("Author Gender Prediction Flask App")
    print("="*60)
    
    # Check if model files exist
    model_files = ['distilbert_model', 'distilbert_tokenizer']
    missing_files = []
    
    for file in model_files:
        if not os.path.exists(file):
            missing_files.append(file)
    
    if missing_files:
        print("ERROR: Missing model files:")
        for file in missing_files:
            print(f"  - {file}")
        print("\nPlease make sure the following files/folders are in the same directory:")
        print("  - distilbert_model/ (folder with model files)")
        print("  - distilbert_tokenizer/ (folder with tokenizer files)")
        print("  - index.html (your website HTML file)")
        exit(1)
    
    # Initialize model
    print("Initializing model...")
    if initialize_model():
        print("\n✅ Model loaded successfully!")
        print(f"Device: {device}")
        print("\nStarting Flask server...")
        print("Access your website at: http://localhost:5000")
        print("API endpoint: http://localhost:5000/api/predict")
        print("Health check: http://localhost:5000/api/health")
        print("\nPress Ctrl+C to stop the server")
        print("="*60)
        
        # Run Flask app
        app.run(
            debug=True, 
            host='0.0.0.0', 
            port=5000,
            threaded=True
        )
    else:
        print("❌ Failed to load model. Please check the error messages above.")
        print("Make sure you have the correct model files in the directory.")
        exit(1)