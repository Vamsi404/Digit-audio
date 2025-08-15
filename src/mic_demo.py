#!/usr/bin/env python3
"""
Microphone Demo for Live Digit Classification
Records 2 seconds of audio and predicts the spoken digit using the trained model.
"""

import os
import sys
import time
import numpy as np
import sounddevice as sd
import soundfile as sf
import tempfile
import wave
from train import DigitClassifier

# Default values
DEFAULT_MODEL = "digit_classifier_logistic_regression.joblib"
DEFAULT_SAMPLE_RATE = 22050
DEFAULT_RECORDING_DURATION = 1.0  # seconds

class MicrophoneDemo:
    """Live microphone demo for digit classification."""
    
    def __init__(self, model_path: str = DEFAULT_MODEL):
        """
        Initialize the microphone demo.
        
        Args:
            model_path: Path to the trained model file
        """
        self.model_path = model_path
        self.classifier = None
        self.sample_rate = DEFAULT_SAMPLE_RATE
        self.recording_duration = DEFAULT_RECORDING_DURATION
        
        # Load the model
        self._load_model()
        
        # Check microphone availability
        self._check_microphone()
    
    def _load_model(self):
        """Load the trained model."""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        
        print(f"Loading model from: {self.model_path}")
        self.classifier = DigitClassifier()
        self.classifier.load_model(self.model_path)
        print(f"Model loaded successfully: {self.classifier.model_type}")
    
    def _check_microphone(self):
        """Check if microphone is available and list devices."""
        try:
            devices = sd.query_devices()
            input_devices = [d for d in devices if d['max_inputs'] > 0]
            
            if not input_devices:
                raise RuntimeError("No input devices (microphones) found!")
            
            print(f"\nAvailable input devices:")
            for i, device in enumerate(input_devices):
                print(f"  {i}: {device['name']} (channels: {device['max_inputs']})")
            
            # Use default input device
            default_input = sd.query_devices(kind='input')
            print(f"\nUsing default input device: {default_input['name']}")
            
        except Exception as e:
            print(f"Warning: Could not query audio devices: {e}")
    
    def record_audio(self, duration: float = None) -> np.ndarray:
        """
        Record audio from microphone.
        
        Args:
            duration: Recording duration in seconds (default: self.recording_duration)
            
        Returns:
            Audio data as numpy array
        """
        if duration is None:
            duration = self.recording_duration
        
        print(f"\n🎤 Recording {duration} seconds of audio...")
        print("   Speak a single digit (0-9) clearly...")
        print("   Recording starts in 3 seconds...")
        
        # Countdown
        for i in range(3, 0, -1):
            print(f"   {i}...")
            time.sleep(1)
        
        print("   🎙️  RECORDING NOW! Speak your digit!")
        
        try:
            # Record audio
            audio_data = sd.rec(
                int(duration * self.sample_rate),
                samplerate=self.sample_rate,
                channels=1,
                dtype=np.float32
            )
            
            # Wait for recording to complete
            sd.wait()
            
            print("   ✅ Recording complete!")
            
            return audio_data.flatten()
            
        except Exception as e:
            print(f"   ❌ Recording failed: {e}")
            return None
    
    def save_audio_temp(self, audio_data: np.ndarray) -> str:
        """
        Save audio data to a temporary WAV file.
        
        Args:
            audio_data: Audio data as numpy array
            
        Returns:
            Path to temporary WAV file
        """
        try:
            # Create temporary file
            temp_file = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
            temp_path = temp_file.name
            temp_file.close()
            
            # Save as WAV file
            sf.write(temp_path, audio_data, self.sample_rate)
            
            return temp_path
            
        except Exception as e:
            print(f"Error saving temporary audio: {e}")
            return None
    
    def predict_digit(self, audio_data: np.ndarray) -> tuple[int, float]:
        """
        Predict digit from audio data.
        
        Args:
            audio_data: Audio data as numpy array
            
        Returns:
            Tuple of (predicted_digit, confidence)
        """
        try:
            # Save audio to temporary file
            temp_path = self.save_audio_temp(audio_data)
            if not temp_path:
                raise ValueError("Could not save temporary audio file")
            
            # Make prediction
            predicted_digit, confidence = self.classifier.predict_single_file(temp_path)
            
            # Clean up temporary file
            try:
                os.unlink(temp_path)
            except:
                pass
            
            return predicted_digit, confidence
            
        except Exception as e:
            print(f"Error during prediction: {e}")
            return None, 0.0
    
    def run_demo(self, num_recordings: int = 1):
        """
        Run the microphone demo.
        
        Args:
            num_recordings: Number of recordings to make
        """
        print(f"\n{'='*60}")
        print("🎤 MICROPHONE DEMO FOR DIGIT CLASSIFICATION")
        print(f"{'='*60}")
        print(f"Model: {self.classifier.model_type}")
        print(f"Recording Duration: {self.recording_duration} seconds")
        print(f"Sample Rate: {self.sample_rate} Hz")
        print(f"Number of Recordings: {num_recordings}")
        
        results = []
        
        for i in range(num_recordings):
            if num_recordings > 1:
                print(f"\n--- Recording {i+1}/{num_recordings} ---")
            
            # Record audio
            audio_data = self.record_audio()
            if audio_data is None:
                print("   Skipping this recording due to error.")
                continue
            
            # Analyze audio
            print("   📊 Analyzing audio...")
            
            # Basic audio analysis
            duration = len(audio_data) / self.sample_rate
            amplitude = np.abs(audio_data).mean()
            print(f"   Audio duration: {duration:.2f} seconds")
            print(f"   Average amplitude: {amplitude:.4f}")
            
            # Check if audio is too quiet
            if amplitude < 0.01:
                print("   ⚠️  Warning: Audio seems very quiet. Speak louder next time.")
            
            # Make prediction
            predicted_digit, confidence = self.predict_digit(audio_data)
            
            if predicted_digit is not None:
                print(f"\n   🎯 PREDICTION RESULTS:")
                print(f"   Predicted Digit: {predicted_digit}")
                print(f"   Confidence: {confidence:.4f} ({confidence*100:.1f}%)")
                
                # Confidence interpretation
                if confidence > 0.9:
                    confidence_level = "🟢 Very High"
                elif confidence > 0.7:
                    confidence_level = "🟡 High"
                elif confidence > 0.5:
                    confidence_level = "🟠 Medium"
                else:
                    confidence_level = "🔴 Low"
                
                print(f"   Confidence Level: {confidence_level}")
                
                results.append({
                    'recording': i + 1,
                    'predicted_digit': predicted_digit,
                    'confidence': confidence,
                    'duration': duration,
                    'amplitude': amplitude
                })
            else:
                print("   ❌ Prediction failed!")
            
            # Wait between recordings
            if i < num_recordings - 1:
                print(f"\n   Waiting 3 seconds before next recording...")
                time.sleep(3)
        
        # Summary
        if results:
            self._display_summary(results)
    
    def _display_summary(self, results: list):
        """Display summary of all recordings."""
        print(f"\n{'='*60}")
        print("📊 DEMO SUMMARY")
        print(f"{'='*60}")
        
        for result in results:
            print(f"Recording {result['recording']}: Digit {result['predicted_digit']} "
                  f"(conf: {result['confidence']:.3f}, duration: {result['duration']:.2f}s)")
        
        # Average confidence
        avg_confidence = np.mean([r['confidence'] for r in results])
        print(f"\nAverage Confidence: {avg_confidence:.3f} ({avg_confidence*100:.1f}%)")
        
        # Most common prediction
        predictions = [r['predicted_digit'] for r in results]
        most_common = max(set(predictions), key=predictions.count)
        print(f"Most Common Prediction: {most_common}")
        
        print(f"\n🎉 Demo completed successfully!")

def main():
    """Main function for command-line interface."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Live microphone demo for digit classification')
    parser.add_argument('--model', default=DEFAULT_MODEL,
                       help=f'Path to the trained model file (default: {DEFAULT_MODEL})')
    parser.add_argument('--duration', type=float, default=DEFAULT_RECORDING_DURATION,
                       help=f'Recording duration in seconds (default: {DEFAULT_RECORDING_DURATION})')
    parser.add_argument('--recordings', type=int, default=1,
                       help='Number of recordings to make (default: 1)')
    parser.add_argument('--sample-rate', type=int, default=DEFAULT_SAMPLE_RATE,
                       help=f'Sample rate for recording (default: {DEFAULT_SAMPLE_RATE})')
    
    args = parser.parse_args()
    
    try:
        # Initialize demo
        demo = MicrophoneDemo(args.model)
        demo.sample_rate = args.sample_rate
        demo.recording_duration = args.duration
        
        # Run demo
        demo.run_demo(args.recordings)
        
    except KeyboardInterrupt:
        print(f"\n\n⏹️  Demo interrupted by user.")
    except Exception as e:
        print(f"\n❌ Error during demo: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

