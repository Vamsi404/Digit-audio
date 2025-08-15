import os
import numpy as np
import pickle
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from features import AudioFeatureExtractor

class DigitClassifier:
    """Train and evaluate models for spoken digit classification."""
    
    def __init__(self, model_type: str = 'logistic_regression'):
        """
        Initialize the classifier.
        
        Args:
            model_type: Type of model to use ('logistic_regression', 'random_forest', 'svm')
        """
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.feature_extractor = AudioFeatureExtractor()
        
        # Initialize model based on type
        if model_type == 'logistic_regression':
            self.model = LogisticRegression(
                max_iter=1000, 
                random_state=42,
                multi_class='multinomial',
                solver='lbfgs'
            )
        elif model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                n_jobs=-1
            )
        elif model_type == 'svm':
            self.model = SVC(
                kernel='rbf',
                random_state=42,
                probability=True
            )
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
    
    def prepare_data(self, train_dir: str, test_dir: str = None):
        """
        Prepare training and test data by extracting features.
        
        Args:
            train_dir: Directory containing training audio files
            test_dir: Directory containing test audio files (optional)
        """
        print("Extracting features from training data...")
        self.train_features, self.train_labels = self.feature_extractor.extract_features_from_directory(train_dir)
        
        if test_dir and os.path.exists(test_dir):
            print("Extracting features from test data...")
            self.test_features, self.test_labels = self.feature_extractor.extract_features_from_directory(test_dir)
        else:
            # Split training data into train/validation if no test directory
            print("Splitting training data into train/validation sets...")
            self.train_features, self.test_features, self.train_labels, self.test_labels = train_test_split(
                self.train_features, self.train_labels, 
                test_size=0.2, random_state=42, stratify=self.train_labels
            )
        
        print(f"Training features shape: {self.train_features.shape}")
        print(f"Test features shape: {self.test_features.shape}")
        print(f"Number of features: {self.train_features.shape[1]}")
        
        # Scale features
        print("Scaling features...")
        self.train_features_scaled = self.scaler.fit_transform(self.train_features)
        self.test_features_scaled = self.scaler.transform(self.test_features)
    
    def train(self, use_cross_validation: bool = True, tune_hyperparameters: bool = False):
        """
        Train the model.
        
        Args:
            use_cross_validation: Whether to use cross-validation
            tune_hyperparameters: Whether to tune hyperparameters using grid search
        """
        if not hasattr(self, 'train_features_scaled'):
            raise ValueError("Data not prepared. Call prepare_data() first.")
        
        if tune_hyperparameters:
            self._tune_hyperparameters()
        else:
            print(f"Training {self.model_type} model...")
            self.model.fit(self.train_features_scaled, self.train_labels)
        
        if use_cross_validation:
            self._perform_cross_validation()
    
    def _tune_hyperparameters(self):
        """Tune hyperparameters using grid search."""
        print("Tuning hyperparameters...")
        
        if self.model_type == 'logistic_regression':
            param_grid = {
                'C': [0.1, 1, 10, 100],
                'penalty': ['l2'],
                'solver': ['lbfgs', 'liblinear']
            }
        elif self.model_type == 'random_forest':
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10]
            }
        elif self.model_type == 'svm':
            param_grid = {
                'C': [0.1, 1, 10],
                'gamma': ['scale', 'auto', 0.001, 0.01]
            }
        
        grid_search = GridSearchCV(
            self.model, param_grid, cv=5, scoring='accuracy', n_jobs=-1
        )
        grid_search.fit(self.train_features_scaled, self.train_labels)
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best cross-validation score: {grid_search.best_score_:.4f}")
        
        self.model = grid_search.best_estimator_
    
    def _perform_cross_validation(self):
        """Perform cross-validation on training data."""
        cv_scores = cross_val_score(
            self.model, self.train_features_scaled, self.train_labels, 
            cv=5, scoring='accuracy'
        )
        print(f"Cross-validation scores: {cv_scores}")
        print(f"Mean CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    def evaluate(self):
        """Evaluate the trained model on test data."""
        if not self.model:
            raise ValueError("Model not trained. Call train() first.")
        
        # Make predictions
        train_predictions = self.model.predict(self.train_features_scaled)
        test_predictions = self.model.predict(self.test_features_scaled)
        
        # Calculate accuracies
        train_accuracy = accuracy_score(self.train_labels, train_predictions)
        test_accuracy = accuracy_score(self.test_labels, test_predictions)
        
        print("\n" + "="*50)
        print("MODEL EVALUATION RESULTS")
        print("="*50)
        print(f"Training Accuracy: {train_accuracy:.4f}")
        print(f"Test Accuracy: {test_accuracy:.4f}")
        
        # Detailed classification report
        print("\nClassification Report (Test Set):")
        print(classification_report(self.test_labels, test_predictions))
        
        # Confusion matrix
        self._plot_confusion_matrix(self.test_labels, test_predictions)
        
        return {
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'predictions': test_predictions
        }
    
    def _plot_confusion_matrix(self, true_labels, predictions):
        """Plot confusion matrix."""
        cm = confusion_matrix(true_labels, predictions)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=range(10), yticklabels=range(10))
        plt.title(f'Confusion Matrix - {self.model_type.replace("_", " ").title()}')
        plt.xlabel('Predicted Digit')
        plt.ylabel('True Digit')
        plt.tight_layout()
        
        # Save the plot
        plot_path = f"confusion_matrix_{self.model_type}.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved as: {plot_path}")
        plt.close()
    
    def save_model(self, model_path: str = None):
        """Save the trained model and scaler."""
        if not self.model:
            raise ValueError("Model not trained. Call train() first.")
        
        if model_path is None:
            model_path = f"digit_classifier_{self.model_type}.joblib"
        
        # Save model and scaler together
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_extractor': self.feature_extractor,
            'model_type': self.model_type
        }
        
        joblib.dump(model_data, model_path)
        print(f"Model saved to: {model_path}")
    
    def load_model(self, model_path: str):
        """Load a trained model."""
        model_data = joblib.load(model_path)
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_extractor = model_data['feature_extractor']
        self.model_type = model_data['model_type']
        print(f"Model loaded from: {model_path}")
    
    def predict_single_file(self, audio_path: str) -> tuple[int, float]:
        """
        Predict digit for a single audio file.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Tuple of (predicted_digit, confidence)
        """
        if not self.model:
            raise ValueError("Model not trained. Call train() first.")
        
        # Extract features
        features = self.feature_extractor.extract_features_from_file(audio_path)
        if features is None:
            raise ValueError(f"Could not extract features from {audio_path}")
        
        # Scale features
        features_scaled = self.scaler.transform(features.reshape(1, -1))
        
        # Make prediction
        prediction = self.model.predict(features_scaled)[0]
        
        # Get confidence (probability)
        if hasattr(self.model, 'predict_proba'):
            confidence = np.max(self.model.predict_proba(features_scaled))
        else:
            confidence = 1.0  # For models without probability estimates
        
        return prediction, confidence

def main():
    """Main training pipeline."""
    # Configuration
    train_dir = "data/train"
    test_dir = "data/test"
    
    # Choose model type
    model_type = 'logistic_regression'  # Options: 'logistic_regression', 'random_forest', 'svm'
    
    print(f"Training {model_type.replace('_', ' ')} for spoken digit classification...")
    print("="*60)
    
    # Initialize classifier
    classifier = DigitClassifier(model_type=model_type)
    
    try:
        # Prepare data
        classifier.prepare_data(train_dir, test_dir)
        
        # Train model
        classifier.train(use_cross_validation=True, tune_hyperparameters=True)
        
        # Evaluate model
        results = classifier.evaluate()
        
        # Save model
        classifier.save_model()
        
        print("\nTraining completed successfully!")
        print(f"Final test accuracy: {results['test_accuracy']:.4f}")
        
        # Example prediction
        if os.path.exists(test_dir):
            test_files = []
            for digit_dir in os.listdir(test_dir):
                digit_path = os.path.join(test_dir, digit_dir)
                if os.path.isdir(digit_path):
                    for audio_file in os.listdir(digit_path):
                        if audio_file.endswith('.wav'):
                            test_files.append(os.path.join(digit_path, audio_file))
                            break  # Just take one file per digit
            
            if test_files:
                example_file = test_files[0]
                predicted_digit, confidence = classifier.predict_single_file(example_file)
                print(f"\nExample prediction for {os.path.basename(example_file)}:")
                print(f"Predicted digit: {predicted_digit}")
                print(f"Confidence: {confidence:.4f}")
    
    except Exception as e:
        print(f"Error during training: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
