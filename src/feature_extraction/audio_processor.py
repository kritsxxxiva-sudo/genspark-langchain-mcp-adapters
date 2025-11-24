"""
Audio processing and feature extraction for Isan traditional music.

This module provides comprehensive audio analysis tools specifically designed
for traditional Isan instruments (Phin and Khaen).
"""

import librosa
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
import logging

logger = logging.getLogger(__name__)


class AudioProcessor:
    """
    Audio processor for traditional Isan music analysis.
    
    Provides methods for extracting various audio features relevant to
    Phin and Khaen instrument recognition and playing style classification.
    """
    
    def __init__(self, 
                 sr: int = 22050,
                 n_mfcc: int = 13,
                 n_fft: int = 2048,
                 hop_length: int = 512,
                 win_length: Optional[int] = None):
        """
        Initialize the audio processor.
        
        Args:
            sr: Sample rate for audio processing
            n_mfcc: Number of MFCC coefficients to extract
            n_fft: FFT window size
            hop_length: Hop length for STFT
            win_length: Window length for STFT
        """
        self.sr = sr
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length or n_fft
        
    def load_audio(self, file_path: str, duration: Optional[float] = None) -> Tuple[np.ndarray, int]:
        """
        Load audio file and optionally trim to duration.
        
        Args:
            file_path: Path to audio file
            duration: Maximum duration in seconds
            
        Returns:
            Tuple of (audio_data, sample_rate)
        """
        try:
            audio, sr = librosa.load(file_path, sr=self.sr, duration=duration)
            return audio, sr
        except Exception as e:
            logger.error(f"Error loading audio file {file_path}: {e}")
            raise
    
    def extract_temporal_features(self, audio: np.ndarray) -> Dict[str, float]:
        """
        Extract temporal features from audio signal.
        
        Args:
            audio: Audio signal
            
        Returns:
            Dictionary of temporal features
        """
        # Zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(audio)[0]
        
        # RMS energy
        rms = librosa.feature.rms(y=audio)[0]
        
        # Temporal centroid
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=self.sr)[0]
        
        features = {
            'zcr_mean': np.mean(zcr),
            'zcr_std': np.std(zcr),
            'rms_mean': np.mean(rms),
            'rms_std': np.std(rms),
            'temporal_centroid': np.mean(spectral_rolloff),
        }
        
        return features
    
    def extract_spectral_features(self, audio: np.ndarray) -> Dict[str, float]:
        """
        Extract spectral features from audio signal.
        
        Args:
            audio: Audio signal
            
        Returns:
            Dictionary of spectral features
        """
        # Compute STFT
        stft = librosa.stft(audio, n_fft=self.n_fft, hop_length=self.hop_length)
        magnitude = np.abs(stft)
        
        # Spectral centroid
        spectral_centroid = librosa.feature.spectral_centroid(S=magnitude, sr=self.sr)[0]
        
        # Spectral rolloff
        spectral_rolloff = librosa.feature.spectral_rolloff(S=magnitude, sr=self.sr)[0]
        
        # Spectral bandwidth
        spectral_bandwidth = librosa.feature.spectral_bandwidth(S=magnitude, sr=self.sr)[0]
        
        # Spectral flux
        spectral_flux = np.sqrt(np.sum(np.diff(magnitude, axis=1)**2, axis=0))
        
        features = {
            'spectral_centroid_mean': np.mean(spectral_centroid),
            'spectral_centroid_std': np.std(spectral_centroid),
            'spectral_rolloff_mean': np.mean(spectral_rolloff),
            'spectral_rolloff_std': np.std(spectral_rolloff),
            'spectral_bandwidth_mean': np.mean(spectral_bandwidth),
            'spectral_bandwidth_std': np.std(spectral_bandwidth),
            'spectral_flux_mean': np.mean(spectral_flux),
        }
        
        return features
    
    def extract_mfcc_features(self, audio: np.ndarray) -> Dict[str, float]:
        """
        Extract MFCC features from audio signal.
        
        Args:
            audio: Audio signal
            
        Returns:
            Dictionary of MFCC features
        """
        # Extract MFCCs
        mfcc = librosa.feature.mfcc(y=audio, sr=self.sr, n_mfcc=self.n_mfcc)
        
        # Extract delta and delta-delta features
        mfcc_delta = librosa.feature.delta(mfcc)
        mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
        
        features = {}
        
        # Add MFCC coefficients
        for i in range(self.n_mfcc):
            features[f'mfcc_{i}_mean'] = np.mean(mfcc[i])
            features[f'mfcc_{i}_std'] = np.std(mfcc[i])
            features[f'mfcc_delta_{i}_mean'] = np.mean(mfcc_delta[i])
            features[f'mfcc_delta_{i}_std'] = np.std(mfcc_delta[i])
            features[f'mfcc_delta2_{i}_mean'] = np.mean(mfcc_delta2[i])
            features[f'mfcc_delta2_{i}_std'] = np.std(mfcc_delta2[i])
        
        return features
    
    def extract_chroma_features(self, audio: np.ndarray) -> Dict[str, float]:
        """
        Extract chroma features from audio signal.
        
        Args:
            audio: Audio signal
            
        Returns:
            Dictionary of chroma features
        """
        # Extract chroma features
        chroma = librosa.feature.chroma_stft(y=audio, sr=self.sr)
        chroma_cqt = librosa.feature.chroma_cqt(y=audio, sr=self.sr)
        chroma_cens = librosa.feature.chroma_cens(y=audio, sr=self.sr)
        
        features = {}
        
        # Add chroma features
        for i in range(12):
            features[f'chroma_{i}_mean'] = np.mean(chroma[i])
            features[f'chroma_{i}_std'] = np.std(chroma[i])
            features[f'chroma_cqt_{i}_mean'] = np.mean(chroma_cqt[i])
            features[f'chroma_cqt_{i}_std'] = np.std(chroma_cqt[i])
            features[f'chroma_cens_{i}_mean'] = np.mean(chroma_cens[i])
            features[f'chroma_cens_{i}_std'] = np.std(chroma_cens[i])
        
        return features
    
    def extract_pitch_features(self, audio: np.ndarray) -> Dict[str, float]:
        """
        Extract pitch-related features from audio signal.
        
        Args:
            audio: Audio signal
            
        Returns:
            Dictionary of pitch features
        """
        # Extract pitch using piptrack
        pitches, magnitudes = librosa.piptrack(y=audio, sr=self.sr)
        
        # Get dominant pitch
        dominant_pitches = []
        for t in range(pitches.shape[1]):
            index = magnitudes[:, t].argmax()
            pitch = pitches[index, t]
            if pitch > 0:
                dominant_pitches.append(pitch)
        
        if dominant_pitches:
            features = {
                'pitch_mean': np.mean(dominant_pitches),
                'pitch_std': np.std(dominant_pitches),
                'pitch_min': np.min(dominant_pitches),
                'pitch_max': np.max(dominant_pitches),
            }
        else:
            features = {
                'pitch_mean': 0.0,
                'pitch_std': 0.0,
                'pitch_min': 0.0,
                'pitch_max': 0.0,
            }
        
        return features
    
    def extract_features(self, audio_input: Union[str, np.ndarray]) -> Dict[str, float]:
        """
        Extract all features from audio input.
        
        Args:
            audio_input: Either file path or audio signal
            
        Returns:
            Dictionary containing all extracted features
        """
        if isinstance(audio_input, str):
            audio, _ = self.load_audio(audio_input)
        else:
            audio = audio_input
        
        # Extract all feature types
        temporal_features = self.extract_temporal_features(audio)
        spectral_features = self.extract_spectral_features(audio)
        mfcc_features = self.extract_mfcc_features(audio)
        chroma_features = self.extract_chroma_features(audio)
        pitch_features = self.extract_pitch_features(audio)
        
        # Combine all features
        all_features = {
            **temporal_features,
            **spectral_features,
            **mfcc_features,
            **chroma_features,
            **pitch_features
        }
        
        return all_features
    
    def extract_features_dataframe(self, audio_files: List[str]) -> pd.DataFrame:
        """
        Extract features from multiple audio files and return as DataFrame.
        
        Args:
            audio_files: List of audio file paths
            
        Returns:
            DataFrame with features for each file
        """
        features_list = []
        file_names = []
        
        for file_path in audio_files:
            try:
                features = self.extract_features(file_path)
                features_list.append(features)
                file_names.append(file_path)
            except Exception as e:
                logger.error(f"Error processing {file_path}: {e}")
                continue
        
        df = pd.DataFrame(features_list, index=file_names)
        return df