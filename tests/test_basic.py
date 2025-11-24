"""
Test suite for the Isan Traditional Music Dataset project.
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import sys
import os

# Add src to path for testing
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../src'))

from feature_extraction.audio_processor import AudioProcessor
from models.classifier import TraditionalMusicClassifier
from utils.helpers import load_config, save_config, validate_metadata, create_metadata_template


class TestAudioProcessor:
    """Test cases for AudioProcessor class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.processor = AudioProcessor(sr=22050, n_mfcc=13)
    
    def test_initialization(self):
        """Test AudioProcessor initialization."""
        assert self.processor.sr == 22050
        assert self.processor.n_mfcc == 13
        assert self.processor.n_fft == 2048
        assert self.processor.hop_length == 512
    
    def test_extract_temporal_features(self):
        """Test temporal feature extraction."""
        # Create dummy audio signal
        audio = np.random.randn(22050)  # 1 second at 22kHz
        features = self.processor.extract_temporal_features(audio)
        
        assert 'zcr_mean' in features
        assert 'zcr_std' in features
        assert 'rms_mean' in features
        assert 'rms_std' in features
        assert 'temporal_centroid' in features
    
    def test_extract_spectral_features(self):
        """Test spectral feature extraction."""
        audio = np.random.randn(22050)
        features = self.processor.extract_spectral_features(audio)
        
        required_features = [
            'spectral_centroid_mean', 'spectral_centroid_std',
            'spectral_rolloff_mean', 'spectral_rolloff_std',
            'spectral_bandwidth_mean', 'spectral_bandwidth_std',
            'spectral_flux_mean'
        ]
        
        for feature in required_features:
            assert feature in features
    
    def test_extract_mfcc_features(self):
        """Test MFCC feature extraction."""
        audio = np.random.randn(22050)
        features = self.processor.extract_mfcc_features(audio)
        
        # Check that we have MFCC coefficients
        assert 'mfcc_0_mean' in features
        assert 'mfcc_0_std' in features
        assert 'mfcc_delta_0_mean' in features
        assert 'mfcc_delta2_0_mean' in features
    
    def test_extract_all_features(self):
        """Test combined feature extraction."""
        audio = np.random.randn(22050)
        features = self.processor.extract_features(audio)
        
        # Should have many features from all categories
        assert len(features) > 50  # Should have many features
        assert all(isinstance(v, (int, float)) for v in features.values())


class TestTraditionalMusicClassifier:
    """Test cases for TraditionalMusicClassifier."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.classifier = TraditionalMusicClassifier(model_type='random_forest')
    
    def test_initialization(self):
        """Test classifier initialization."""
        assert self.classifier.model_type == 'random_forest'
        assert self.classifier.is_trained == False
        assert self.classifier.classes is None
    
    def test_model_types(self):
        """Test different model types."""
        for model_type in ['random_forest', 'gradient_boosting', 'svm', 'neural_network']:
            classifier = TraditionalMusicClassifier(model_type=model_type)
            assert classifier.model_type == model_type
    
    def test_training(self):
        """Test model training."""
        # Create dummy data
        np.random.seed(42)
        X = np.random.randn(100, 50)  # 100 samples, 50 features
        y = np.random.choice(['phin', 'khaen'], 100)
        
        results = self.classifier.train(X, y, test_size=0.3)
        
        assert 'accuracy' in results
        assert 'cv_mean' in results
        assert self.classifier.is_trained == True
        assert self.classifier.classes is not None
    
    def test_prediction_without_training(self):
        """Test that prediction fails without training."""
        X = np.random.randn(10, 50)
        
        with pytest.raises(ValueError, match="Model must be trained"):
            self.classifier.predict(X)


class TestUtils:
    """Test cases for utility functions."""
    
    def test_create_metadata_template(self):
        """Test metadata template creation."""
        template = create_metadata_template()
        
        assert 'file_info' in template
        assert 'instrument_info' in template
        assert 'performer_info' in template
        assert 'ethics' in template
    
    def test_validate_metadata(self):
        """Test metadata validation."""
        # Valid metadata
        valid_metadata = {
            'file_info': {'filename': 'test.wav'},
            'instrument_info': {'instrument': 'phin'},
            'performer_info': {'consent_given': True},
            'ethics': {'cultural_attribution': 'Isan tradition'}
        }
        
        errors = validate_metadata(valid_metadata)
        assert len(errors) == 0
        
        # Invalid metadata
        invalid_metadata = {
            'file_info': {},
            'instrument_info': {'instrument': 'invalid'},
            'performer_info': {},
            'ethics': {}
        }
        
        errors = validate_metadata(invalid_metadata)
        assert len(errors) > 0


class TestConfiguration:
    """Test cases for configuration handling."""
    
    def test_load_save_config(self, tmp_path):
        """Test configuration loading and saving."""
        # Test data
        config_data = {
            'audio': {
                'sample_rate': 22050,
                'n_mfcc': 13
            },
            'model': {
                'type': 'random_forest',
                'params': {}
            }
        }
        
        # Test YAML
        yaml_path = tmp_path / "config.yaml"
        save_config(config_data, yaml_path)
        loaded_yaml = load_config(yaml_path)
        assert loaded_yaml == config_data
        
        # Test JSON
        json_path = tmp_path / "config.json"
        save_config(config_data, json_path)
        loaded_json = load_config(json_path)
        assert loaded_json == config_data


if __name__ == "__main__":
    pytest.main([__file__])