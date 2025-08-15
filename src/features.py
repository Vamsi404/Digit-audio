import os
import numpy as np
import librosa
from typing import List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class AudioFeatureExtractor:
    """Extract audio features for spoken digit classification."""
    
    def __init__(self, 
                 sample_rate: int = 22050,
                 n_mfcc: int = 13,
                 n_fft: int = 2048,
                 hop_length: int = 512):
        """
        Initialize the feature extractor.
        
        Args:
            sample_rate: Target sample rate for audio files
            n_mfcc: Number of MFCC coefficients
            n_fft: FFT window size
            hop_length: Number of samples between successive frames
        """
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length
    
    def extract_features_from_file(self, audio_path: str) -> np.ndarray:
        """
        Extract features from a single audio file.
        
        Args:
            audio_path: Path to the audio file
            
        Returns:
            Feature vector as numpy array
        """
        try:
            # Load audio file
            audio, sr = librosa.load(audio_path, sr=self.sample_rate)
            
            # Extract MFCCs
            mfccs = librosa.feature.mfcc(
                y=audio, 
                sr=sr, 
                n_mfcc=self.n_mfcc,
                n_fft=self.n_fft,
                hop_length=self.hop_length
            )
            
            # Extract delta features (first order)
            mfcc_delta = librosa.feature.delta(mfccs)
            
            # Extract delta-delta features (second order)
            mfcc_delta2 = librosa.feature.delta(mfccs, order=2)
            
            # Concatenate all features
            features = np.concatenate([mfccs, mfcc_delta, mfcc_delta2], axis=0)
            
            # Compute statistics across time dimension (mean, std, min, max)
            feature_stats = np.concatenate([
                np.mean(features, axis=1),
                np.std(features, axis=1),
                np.min(features, axis=1),
                np.max(features, axis=1)
            ])
            
            return feature_stats
            
        except Exception as e:
            print(f"Error processing {audio_path}: {e}")
            return None
    
    def extract_features_from_directory(self, data_dir: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract features from all audio files in a directory.
        
        Args:
            data_dir: Directory containing audio files organized by digit class
            
        Returns:
            Tuple of (features, labels) where features is a 2D array and labels is a 1D array
        """
        features_list = []
        labels_list = []
        
        # Walk through the directory structure
        for digit_dir in sorted(os.listdir(data_dir)):
            digit_path = os.path.join(data_dir, digit_dir)
            
            if os.path.isdir(digit_path):
                digit_label = int(digit_dir)
                
                # Process all audio files in this digit directory
                for audio_file in os.listdir(digit_path):
                    if audio_file.endswith('.wav'):
                        audio_path = os.path.join(digit_path, audio_file)
                        features = self.extract_features_from_file(audio_path)
                        
                        if features is not None:
                            features_list.append(features)
                            labels_list.append(digit_label)
        
        if not features_list:
            raise ValueError("No valid audio files found in the directory")
        
        return np.array(features_list), np.array(labels_list)
    
    def get_feature_names(self) -> List[str]:
        """Get descriptive names for the extracted features."""
        base_names = [f"mfcc_{i}" for i in range(self.n_mfcc)]
        delta_names = [f"mfcc_delta_{i}" for i in range(self.n_mfcc)]
        delta2_names = [f"mfcc_delta2_{i}" for i in range(self.n_mfcc)]
        
        all_names = base_names + delta_names + delta2_names
        
        # Add statistical feature names
        stat_names = []
        for name in all_names:
            stat_names.extend([f"{name}_mean", f"{name}_std", f"{name}_min", f"{name}_max"])
        
        return stat_names

def main():
    """Example usage of the feature extractor."""
    # Initialize feature extractor
    extractor = AudioFeatureExtractor()
    
    # Example: extract features from train data
    train_dir = "data/train"
    if os.path.exists(train_dir):
        print("Extracting features from training data...")
        train_features, train_labels = extractor.extract_features_from_directory(train_dir)
        print(f"Training features shape: {train_features.shape}")
        print(f"Training labels shape: {train_labels.shape}")
        print(f"Number of features per sample: {train_features.shape[1]}")
        print(f"Feature names: {extractor.get_feature_names()[:10]}...")  # Show first 10
        
        # Example: extract features from test data
        test_dir = "data/test"
        if os.path.exists(test_dir):
            print("\nExtracting features from test data...")
            test_features, test_labels = extractor.extract_features_from_directory(test_dir)
            print(f"Test features shape: {test_features.shape}")
            print(f"Test labels shape: {test_labels.shape}")

if __name__ == "__main__":
    main()
