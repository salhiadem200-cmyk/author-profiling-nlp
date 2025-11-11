# Author Gender Profiling Web Application

A Flask web application that uses DistilBERT to predict the gender of text authors. The application features a beautiful 3D interface with glassmorphism design and real-time text analysis.

## Features

- **AI-Powered Gender Detection**: Uses DistilBERT model for accurate author gender prediction
- **Beautiful 3D Interface**: Modern glassmorphism design with 3D background
- **Real-time Analysis**: Instant text processing with confidence scores
- **Text Statistics**: Word count, sentence count, and processing time
- **Responsive Design**: Works on desktop and mobile devices

## Prerequisites

- Python 3.8 or higher
- Your trained DistilBERT model files:
  - `distilbert_model/` (folder with model files)
  - `distilbert_tokenizer/` (folder with tokenizer files)

## Installation

1. **Clone or download the project files**

2. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify your model files are present**:
   - `distilbert_model/` folder with model files
   - `distilbert_tokenizer/` folder with tokenizer files
   - `index.html` (web interface)
   - `main.py` (Flask application)

## Running the Application

1. **Start the Flask server**:
   ```bash
   python main.py
   ```

2. **Open your web browser** and navigate to:
   ```
   http://localhost:5000
   ```

3. **Use the application**:
   - Paste or type text in the text area
   - Click "Analyze Author Gender" button
   - View the prediction results with confidence scores

## API Endpoints

- **GET** `/` - Main web interface
- **POST** `/api/predict` - Gender prediction API
- **GET** `/api/health` - Health check endpoint

### API Usage Example

```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Your text here for analysis"}'
```

## File Structure

```
project/
├── main.py                    # Flask application
├── index.html                 # Web interface
├── requirements.txt           # Python dependencies
├── README.md                  # This file
├── distilbert_model/         # Your trained model files
│   ├── config.json
│   └── model.safetensors
└── distilbert_tokenizer/     # Your tokenizer files
    ├── special_tokens_map.json
    ├── tokenizer_config.json
    ├── tokenizer.json
    └── vocab.txt
```

## Model Information

- **Model Type**: DistilBERT
- **Task**: Binary classification (Male/Female)
- **Accuracy**: 94.2% (as configured in the application)
- **Input**: Text (minimum 10 characters)
- **Output**: Gender prediction with confidence score

## Troubleshooting

### Common Issues

1. **Model not loading**:
   - Ensure `distilbert_model/` and `distilbert_tokenizer/` folders exist
   - Check that all required model files are present

2. **Port already in use**:
   - Change the port in `main.py` (line 321): `app.run(port=5001)`

3. **Dependencies not found**:
   - Run: `pip install -r requirements.txt`

4. **CUDA/GPU issues**:
   - The app automatically uses CPU if CUDA is not available
   - No action needed - it will work on CPU

### Performance Notes

- First prediction may take longer due to model loading
- Subsequent predictions are faster
- Processing time depends on text length and system performance

## Development

To modify the application:

1. **Backend changes**: Edit `main.py`
2. **Frontend changes**: Edit `index.html`
3. **Styling**: Modify CSS in the `<style>` section of `index.html`

## License

This project is for educational and research purposes.



