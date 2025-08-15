#!/usr/bin/env python3
"""
Comprehensive test script for evaluating trained digit classification models.
"""

import os
import numpy as np
import argparse
import time
from collections import defaultdict, Counter
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    accuracy_score,
    precision_recall_fscore_support
)
import matplotlib.pyplot as plt
import seaborn as sns
from train import DigitClassifier

# Default values
DEFAULT_MODEL = "digit_classifier_logistic_regression.joblib"
DEFAULT_TEST_DIR = "data/test"

class ModelTester:
    """Comprehensive testing and evaluation of trained models."""
    
    def __init__(self, model_path: str):
        """
        Initialize the tester with a trained model.
        
        Args:
            model_path: Path to the trained model file
        """
        self.model_path = model_path
        self.classifier = None
        self.test_results = None
        
        # Load the model
        self._load_model()
    
    def _load_model(self):
        """Load the trained model."""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        
        print(f"Loading model from: {self.model_path}")
        self.classifier = DigitClassifier()
        self.classifier.load_model(self.model_path)
        print(f"Model loaded successfully: {self.classifier.model_type}")
    
    def run_comprehensive_test(self, test_dir: str, save_results: bool = True):
        """
        Run comprehensive testing on the entire test dataset.
        
        Args:
            test_dir: Directory containing test audio files
            save_results: Whether to save detailed results to files
        """
        if not os.path.exists(test_dir):
            raise FileNotFoundError(f"Test directory not found: {test_dir}")
        
        print(f"\n{'='*60}")
        print("COMPREHENSIVE MODEL TESTING")
        print(f"{'='*60}")
        print(f"Test Directory: {test_dir}")
        print(f"Model Type: {self.classifier.model_type}")
        
        # Collect all test files and their true labels
        test_files, true_labels = self._collect_test_data(test_dir)
        
        if not test_files:
            print("No test files found!")
            return
        
        print(f"Total test files: {len(test_files)}")
        print(f"True labels distribution: {dict(sorted(Counter(true_labels).items()))}")
        
        # Run predictions
        print("\nRunning predictions...")
        start_time = time.time()
        
        predictions, confidences, processing_times = self._run_predictions(test_files)
        
        end_time = time.time()
        total_time = end_time - start_time
        
        print(f"Predictions completed in {total_time:.2f} seconds")
        print(f"Average time per file: {total_time/len(test_files):.4f} seconds")
        
        # Calculate metrics
        self.test_results = self._calculate_metrics(
            true_labels, predictions, confidences, processing_times
        )
        
        # Display results
        self._display_results()
        
        # Save results if requested
        if save_results:
            self._save_results(test_dir)
        
        return self.test_results
    
    def _collect_test_data(self, test_dir: str):
        """Collect all test files and their true labels."""
        test_files = []
        true_labels = []
        
        for digit_dir in sorted(os.listdir(test_dir)):
            digit_path = os.path.join(test_dir, digit_dir)
            
            if os.path.isdir(digit_path):
                try:
                    digit_label = int(digit_dir)
                    
                    # Get all audio files in this digit directory
                    for audio_file in os.listdir(digit_path):
                        if audio_file.endswith('.wav'):
                            audio_path = os.path.join(digit_path, audio_file)
                            test_files.append(audio_path)
                            true_labels.append(digit_label)
                            
                except ValueError:
                    print(f"Warning: Skipping non-digit directory: {digit_dir}")
                    continue
        
        return test_files, true_labels
    
    def _run_predictions(self, test_files):
        """Run predictions on all test files."""
        predictions = []
        confidences = []
        processing_times = []
        
        for i, audio_file in enumerate(test_files):
            if (i + 1) % 50 == 0:
                print(f"Processing file {i + 1}/{len(test_files)}...")
            
            start_time = time.time()
            
            try:
                predicted_digit, confidence = self.classifier.predict_single_file(audio_file)
                predictions.append(predicted_digit)
                confidences.append(confidence)
                
            except Exception as e:
                print(f"Error processing {os.path.basename(audio_file)}: {e}")
                # Use a fallback prediction (could be improved)
                predictions.append(-1)  # Invalid prediction
                confidences.append(0.0)
            
            processing_time = time.time() - start_time
            processing_times.append(processing_time)
        
        return predictions, confidences, processing_times
    
    def _calculate_metrics(self, true_labels, predictions, confidences, processing_times):
        """Calculate comprehensive evaluation metrics."""
        # Filter out invalid predictions
        valid_indices = [i for i, p in enumerate(predictions) if p != -1]
        
        if not valid_indices:
            raise ValueError("No valid predictions found!")
        
        valid_true = [true_labels[i] for i in valid_indices]
        valid_pred = [predictions[i] for i in valid_indices]
        valid_conf = [confidences[i] for i in valid_indices]
        valid_times = [processing_times[i] for i in valid_indices]
        
        # Basic accuracy metrics
        overall_accuracy = accuracy_score(valid_true, valid_pred)
        
        # Per-digit metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            valid_true, valid_pred, average=None, labels=range(10)
        )
        
        # Per-digit accuracy
        digit_accuracy = {}
        for digit in range(10):
            digit_indices = [i for i, label in enumerate(valid_true) if label == digit]
            if digit_indices:
                digit_correct = sum(1 for i in digit_indices if valid_pred[i] == digit)
                digit_accuracy[digit] = digit_correct / len(digit_indices)
            else:
                digit_accuracy[digit] = 0.0
        
        # Confidence analysis
        confidence_stats = {
            'mean': np.mean(valid_conf),
            'std': np.std(valid_conf),
            'min': np.min(valid_conf),
            'max': np.max(valid_conf),
            'median': np.median(valid_conf)
        }
        
        # Processing time analysis
        time_stats = {
            'mean': np.mean(valid_times),
            'std': np.std(valid_times),
            'min': np.min(valid_times),
            'max': np.max(valid_times),
            'total': np.sum(valid_times)
        }
        
        return {
            'overall_accuracy': overall_accuracy,
            'total_files': len(valid_true),
            'valid_predictions': len(valid_indices),
            'digit_accuracy': digit_accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'support': support,
            'confidence_stats': confidence_stats,
            'time_stats': time_stats,
            'true_labels': valid_true,
            'predictions': valid_pred,
            'confidences': valid_conf,
            'processing_times': valid_times
        }
    
    def _display_results(self):
        """Display comprehensive test results."""
        if not self.test_results:
            print("No test results to display!")
            return
        
        results = self.test_results
        
        print(f"\n{'='*60}")
        print("TEST RESULTS SUMMARY")
        print(f"{'='*60}")
        
        # Overall performance
        print(f"Overall Accuracy: {results['overall_accuracy']:.4f} ({results['overall_accuracy']*100:.2f}%)")
        print(f"Total Files Tested: {results['total_files']}")
        print(f"Valid Predictions: {results['valid_predictions']}")
        
        # Per-digit performance
        print(f"\n{'='*40}")
        print("PER-DIGIT PERFORMANCE")
        print(f"{'='*40}")
        print(f"{'Digit':<6} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'Support':<8}")
        print("-" * 60)
        
        for digit in range(10):
            acc = results['digit_accuracy'][digit]
            prec = results['precision'][digit]
            rec = results['recall'][digit]
            f1 = results['f1_score'][digit]
            sup = results['support'][digit]
            
            print(f"{digit:<6} {acc:<10.4f} {prec:<10.4f} {rec:<10.4f} {f1:<10.4f} {sup:<8.0f}")
        
        # Confidence analysis
        conf_stats = results['confidence_stats']
        print(f"\n{'='*40}")
        print("CONFIDENCE ANALYSIS")
        print(f"{'='*40}")
        print(f"Mean Confidence: {conf_stats['mean']:.4f}")
        print(f"Std Confidence:  {conf_stats['std']:.4f}")
        print(f"Min Confidence:  {conf_stats['min']:.4f}")
        print(f"Max Confidence:  {conf_stats['max']:.4f}")
        print(f"Median Confidence: {conf_stats['median']:.4f}")
        
        # Performance analysis
        time_stats = results['time_stats']
        print(f"\n{'='*40}")
        print("PERFORMANCE ANALYSIS")
        print(f"{'='*40}")
        print(f"Total Processing Time: {time_stats['total']:.2f} seconds")
        print(f"Mean Time per File:   {time_stats['mean']:.4f} seconds")
        print(f"Std Time per File:    {time_stats['std']:.4f} seconds")
        

    
    def _save_results(self, test_dir):
        """Save detailed results to files."""
        if not self.test_results:
            print("No results to save!")
            return
        
        # Create results directory
        results_dir = "test_results"
        os.makedirs(results_dir, exist_ok=True)
        
        # Save confusion matrix
        self._save_confusion_matrix(results_dir)
        
        # Save detailed results
        self._save_detailed_results(results_dir, test_dir)
        
        print(f"\nResults saved to: {results_dir}/")
    
    def _save_confusion_matrix(self, results_dir):
        """Save confusion matrix visualization."""
        results = self.test_results
        
        cm = confusion_matrix(results['true_labels'], results['predictions'])
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=range(10), yticklabels=range(10))
        plt.title(f'Confusion Matrix - {self.classifier.model_type.replace("_", " ").title()}\n'
                  f'Overall Accuracy: {results["overall_accuracy"]:.4f}')
        plt.xlabel('Predicted Digit')
        plt.ylabel('True Digit')
        plt.tight_layout()
        
        plot_path = os.path.join(results_dir, f"confusion_matrix_{self.classifier.model_type}.png")
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Confusion matrix saved: {plot_path}")
    
    def _save_detailed_results(self, results_dir, test_dir):
        """Save detailed results to text file."""
        results = self.test_results
        
        results_file = os.path.join(results_dir, f"test_results_{self.classifier.model_type}.txt")
        
        with open(results_file, 'w') as f:
            f.write("COMPREHENSIVE TEST RESULTS\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Model: {self.classifier.model_type}\n")
            f.write(f"Test Directory: {test_dir}\n")
            f.write(f"Overall Accuracy: {results['overall_accuracy']:.4f}\n")
            f.write(f"Total Files: {results['total_files']}\n\n")
            
            # Per-digit results
            f.write("PER-DIGIT RESULTS:\n")
            f.write("-" * 30 + "\n")
            for digit in range(10):
                acc = results['digit_accuracy'][digit]
                prec = results['precision'][digit]
                rec = results['recall'][digit]
                f1 = results['f1_score'][digit]
                sup = results['support'][digit]
                
                f.write(f"Digit {digit}: Acc={acc:.4f}, Prec={prec:.4f}, Rec={rec:.4f}, F1={f1:.4f}, Support={sup}\n")
            

        
        print(f"Detailed results saved: {results_file}")

def main():
    """Main function for command-line interface."""
    parser = argparse.ArgumentParser(description='Comprehensive testing of trained digit classification models')
    parser.add_argument('--model', default=DEFAULT_MODEL,
                       help=f'Path to the trained model file (default: {DEFAULT_MODEL})')
    parser.add_argument('--test-dir', default=DEFAULT_TEST_DIR,
                       help=f'Directory containing test audio files (default: {DEFAULT_TEST_DIR})')
    parser.add_argument('--no-save', action='store_true',
                       help='Do not save results to files')
    
    args = parser.parse_args()
    
    try:
        # Initialize tester
        tester = ModelTester(args.model)
        
        # Run comprehensive test
        results = tester.run_comprehensive_test(
            args.test_dir, 
            save_results=not args.no_save
        )
        
        print(f"\n{'='*60}")
        print("TESTING COMPLETED SUCCESSFULLY!")
        print(f"{'='*60}")
        
    except Exception as e:
        print(f"Error during testing: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
