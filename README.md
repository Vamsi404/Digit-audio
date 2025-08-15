# Spoken Digit Classification

A Python project for classifying spoken digits (0-9) from audio files using machine learning.

## Project Structure

```
Digit_Audio2/
├── data/
│   ├── train/          # Training audio files organized by digit (0-9)
│   └── test/           # Test audio files organized by digit (0-9)
├── src/
│   ├── features.py     # Audio feature extraction using librosa
│   ├── train.py        # Model training and evaluation
│   ├── test.py         # Comprehensive model testing
│   ├── predict.py      # Prediction script for audio files
│   └── mic_demo.py     # Live microphone demo
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## Features

- **Audio Feature Extraction**: Extracts MFCCs, deltas, and delta-deltas using librosa
- **Multiple Models**: Supports Logistic Regression, Random Forest, and SVM
- **Hyperparameter Tuning**: Automatic hyperparameter optimization using GridSearchCV
- **Cross-validation**: 5-fold cross-validation for robust evaluation
- **Feature Scaling**: StandardScaler for normalized features
- **Model Persistence**: Save and load trained models
- **Visualization**: Confusion matrix plots

## Installation

1. Install Python dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### 1. Feature Extraction

Run the feature extraction module to see how features are extracted:

```bash
cd src
python features.py
```

### 2. Model Training

Train a model on your audio data:

```bash
cd src
python train.py
```

### 3. Live Microphone Demo

Test your model in real-time with your microphone:

```bash
cd src
python mic_demo.py
```

**Options:**
- `--duration 2.0`: Recording duration in seconds (default: 2.0)
- `--recordings 3`: Number of recordings to make (default: 1)
- `--sample-rate 22050`: Sample rate for recording (default: 22050)
- `--model my_model.joblib`: Use a different trained model

**Example:**
```bash
# Record 3 digits with 1.5 second recordings
python mic_demo.py --duration 1.5 --recordings 3
```

By default, this will:
- Use Logistic Regression model
- Extract features from `../data/train` and `../data/test`
- Perform hyperparameter tuning
- Use cross-validation
- Save the trained model
- Generate evaluation metrics and confusion matrix

### 3. Custom Training

You can modify the training parameters in `train.py`:

```python
# Change model type
model_type = 'random_forest'  # Options: 'logistic_regression', 'random_forest', 'svm'

# Disable hyperparameter tuning
classifier.train(use_cross_validation=True, tune_hyperparameters=False)
```

## Model Types

1. **Logistic Regression**: Fast, interpretable, good baseline
2. **Random Forest**: Robust, handles non-linear relationships
3. **SVM**: Good for high-dimensional data, but slower

## Feature Extraction Details

The system extracts the following features from each audio file:
- **MFCCs**: 13 Mel-frequency cepstral coefficients
- **Deltas**: First-order differences of MFCCs
- **Delta-deltas**: Second-order differences of MFCCs
- **Statistics**: Mean, standard deviation, min, max across time frames

Total features per audio file: 156 (13 × 3 × 4)

## Output Files

After training, you'll get:
- `digit_classifier_{model_type}.joblib`: Trained model file
- `confusion_matrix_{model_type}.png`: Confusion matrix visualization

## Data Organization

Your audio files should be organized as:
```
data/
├── train/
│   ├── 0/          # Digit 0 training samples
│   ├── 1/          # Digit 1 training samples
│   └── ...
└── test/
    ├── 0/          # Digit 0 test samples
    ├── 1/          # Digit 1 test samples
    └── ...
```

## Performance Tips

- **Feature Extraction**: This is the most time-consuming part. Consider using multiprocessing for large datasets.
- **Model Selection**: Start with Logistic Regression for quick results, then try Random Forest for better performance.
- **Hyperparameter Tuning**: Enable for better results but increases training time significantly.

## Troubleshooting

- **Memory Issues**: Reduce `n_mfcc` or use smaller audio files
- **Slow Training**: Disable hyperparameter tuning or use smaller parameter grids
- **Audio Loading Errors**: Ensure audio files are valid WAV format and not corrupted
