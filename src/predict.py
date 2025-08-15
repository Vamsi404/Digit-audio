#!/usr/bin/env python3
"""
Simple script to predict digits from audio files using a trained model.
"""

import os
import sys
import argparse
from train import DigitClassifier

# Default values for quick testing
DEFAULT_MODEL = "digit_classifier_logistic_regression.joblib"
DEFAULT_TEST_AUDIO = "data/test/0/0_george_0.wav"
DEFAULT_TEST_DIR = "data/test"

def predict_audio_file(model_path: str, audio_path: str):
    """
    Predict digit from a single audio file.
    
    Args:
        model_path: Path to the trained model file
        audio_path: Path to the audio file to classify
    """
    if not os.path.exists(model_path):
        print(f"Error: Model file not found: {model_path}")
        return
    
    if not os.path.exists(audio_path):
        print(f"Error: Audio file not found: {audio_path}")
        return
    
    try:
        # Load the trained model
        classifier = DigitClassifier()
        classifier.load_model(model_path)
        
        # Make prediction
        predicted_digit, confidence = classifier.predict_single_file(audio_path)
        
        print(f"\nPrediction Results for: {os.path.basename(audio_path)}")
        print("=" * 50)
        print(f"Predicted Digit: {predicted_digit}")
        print(f"Confidence: {confidence:.4f}")
        
        if confidence < 0.5:
            print("Warning: Low confidence prediction")
        
    except Exception as e:
        print(f"Error during prediction: {e}")

def predict_directory(model_path: str, audio_dir: str):
    """
    Predict digits from all audio files in a directory.
    
    Args:
        model_path: Path to the trained model file
        audio_dir: Directory containing audio files
    """
    if not os.path.exists(model_path):
        print(f"Error: Model file not found: {model_path}")
        return
    
    if not os.path.exists(audio_dir):
        print(f"Error: Audio directory not found: {audio_dir}")
        return
    
    try:
        # Load the trained model
        classifier = DigitClassifier()
        classifier.load_model(model_path)
        
        # Get all audio files
        audio_files = []
        for root, dirs, files in os.walk(audio_dir):
            for file in files:
                if file.endswith('.wav'):
                    audio_files.append(os.path.join(root, file))
        
        if not audio_files:
            print(f"No WAV files found in {audio_dir}")
            return
        
        print(f"Found {len(audio_files)} audio files to classify")
        print("=" * 60)
        
        # Classify each file
        results = []
        for audio_file in sorted(audio_files):
            try:
                predicted_digit, confidence = classifier.predict_single_file(audio_file)
                results.append({
                    'file': os.path.basename(audio_file),
                    'predicted': predicted_digit,
                    'confidence': confidence
                })
                
                print(f"{os.path.basename(audio_file):<30} → {predicted_digit} (conf: {confidence:.3f})")
                
            except Exception as e:
                print(f"{os.path.basename(audio_file):<30} → ERROR: {e}")
        
        # Summary
        print("\n" + "=" * 60)
        print("SUMMARY")
        print("=" * 60)
        
        # Count predictions
        prediction_counts = {}
        for result in results:
            digit = result['predicted']
            prediction_counts[digit] = prediction_counts.get(digit, 0) + 1
        
        for digit in sorted(prediction_counts.keys()):
            count = prediction_counts[digit]
            print(f"Digit {digit}: {count} predictions")
        
        # Average confidence
        avg_confidence = sum(r['confidence'] for r in results) / len(results)
        print(f"\nAverage confidence: {avg_confidence:.3f}")
        
    except Exception as e:
        print(f"Error during batch prediction: {e}")

def run_default_test():
    """Run a default test with the trained model."""
    print("Running default test with trained model...")
    print("=" * 50)
    
    # Check if default model exists
    if not os.path.exists(DEFAULT_MODEL):
        print(f"Default model not found: {DEFAULT_MODEL}")
        print("Please train a model first using: python3 src/train.py")
        return
    
    # Check if default test audio exists
    if os.path.exists(DEFAULT_TEST_AUDIO):
        print(f"Testing with: {DEFAULT_TEST_AUDIO}")
        predict_audio_file(DEFAULT_MODEL, DEFAULT_TEST_AUDIO)
    else:
        print(f"Default test audio not found: {DEFAULT_TEST_AUDIO}")
    
    # Also test with a few files from test directory
    if os.path.exists(DEFAULT_TEST_DIR):
        print(f"\nTesting with a few files from: {DEFAULT_TEST_DIR}")
        test_files = []
        for digit_dir in sorted(os.listdir(DEFAULT_TEST_DIR)):
            digit_path = os.path.join(DEFAULT_TEST_DIR, digit_dir)
            if os.path.isdir(digit_path):
                for audio_file in os.listdir(digit_path):
                    if audio_file.endswith('.wav'):
                        test_files.append(os.path.join(digit_path, audio_file))
                        break  # Just take one file per digit
        
        if test_files:
            print(f"Found {len(test_files)} test files (one per digit)")
            for test_file in test_files[:5]:  # Test first 5 files
                try:
                    classifier = DigitClassifier()
                    classifier.load_model(DEFAULT_MODEL)
                    predicted_digit, confidence = classifier.predict_single_file(test_file)
                    print(f"{os.path.basename(test_file):<25} → {predicted_digit} (conf: {confidence:.3f})")
                except Exception as e:
                    print(f"{os.path.basename(test_file):<25} → ERROR: {e}")

def main():
    """Main function for command-line interface."""
    parser = argparse.ArgumentParser(description='Predict digits from audio files')
    parser.add_argument('--model', default=DEFAULT_MODEL, 
                       help=f'Path to the trained model file (default: {DEFAULT_MODEL})')
    parser.add_argument('--audio', default=None,
                       help='Path to audio file or directory (default: run default test)')
    parser.add_argument('--batch', action='store_true', 
                       help='Process all audio files in directory (if audio is a directory)')
    parser.add_argument('--default', action='store_true',
                       help='Run default test with trained model')
    
    args = parser.parse_args()
    
    # If no arguments provided or --default flag used, run default test
    if len(sys.argv) == 1 or args.default:
        run_default_test()
        return
    
    # If audio path is provided, process it
    if args.audio:
        if os.path.isdir(args.audio) and args.batch:
            print(f"Batch processing audio files in: {args.audio}")
            predict_directory(args.model, args.audio)
        elif os.path.isfile(args.audio):
            print(f"Processing single audio file: {args.audio}")
            predict_audio_file(args.model, args.audio)
        elif os.path.isdir(args.audio):
            print(f"Directory detected: {args.audio}")
            print("Use --batch flag to process all files in directory")
            print("Or specify a single audio file path")
        else:
            print(f"Error: {args.audio} is not a valid file or directory")
    else:
        # No audio path provided, run default test
        run_default_test()

if __name__ == "__main__":
    main()
