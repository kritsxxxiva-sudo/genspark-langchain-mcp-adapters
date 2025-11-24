"""
Utility functions for the Isan traditional music dataset.
"""

import os
import json
import yaml
import logging
from typing import Dict, List, Optional, Union
from pathlib import Path


def setup_logging(level: str = 'INFO', log_file: Optional[str] = None):
    """
    Set up logging configuration.
    
    Args:
        level: Logging level ('DEBUG', 'INFO', 'WARNING', 'ERROR')
        log_file: Optional log file path
    """
    logging_config = {
        'level': getattr(logging, level.upper()),
        'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    }
    
    if log_file:
        logging_config['filename'] = log_file
        logging_config['filemode'] = 'a'
    
    logging.basicConfig(**logging_config)


def load_config(config_path: Union[str, Path]) -> Dict:
    """
    Load configuration from YAML or JSON file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    if config_path.suffix.lower() in ['.yaml', '.yml']:
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    elif config_path.suffix.lower() == '.json':
        with open(config_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    else:
        raise ValueError(f"Unsupported configuration file format: {config_path.suffix}")


def save_config(config: Dict, config_path: Union[str, Path]):
    """
    Save configuration to YAML or JSON file.
    
    Args:
        config: Configuration dictionary
        config_path: Path to save configuration file
    """
    config_path = Path(config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    
    if config_path.suffix.lower() in ['.yaml', '.yml']:
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
    elif config_path.suffix.lower() == '.json':
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
    else:
        raise ValueError(f"Unsupported configuration file format: {config_path.suffix}")


def get_project_root() -> Path:
    """
    Get the project root directory.
    
    Returns:
        Path to project root
    """
    return Path(__file__).parent.parent.parent


def ensure_directory(path: Union[str, Path]):
    """
    Ensure directory exists, create if it doesn't.
    
    Args:
        path: Directory path
    """
    Path(path).mkdir(parents=True, exist_ok=True)


def list_audio_files(directory: Union[str, Path], 
                    extensions: Optional[List[str]] = None) -> List[Path]:
    """
    List audio files in a directory.
    
    Args:
        directory: Directory to search
        extensions: List of file extensions to include (e.g., ['.wav', '.mp3'])
        
    Returns:
        List of audio file paths
    """
    if extensions is None:
        extensions = ['.wav', '.mp3', '.flac', '.m4a', '.ogg']
    
    directory = Path(directory)
    audio_files = []
    
    for ext in extensions:
        audio_files.extend(directory.glob(f'*{ext}'))
        audio_files.extend(directory.glob(f'*{ext.upper()}'))
    
    return sorted(list(set(audio_files)))  # Remove duplicates and sort


def create_metadata_template() -> Dict:
    """
    Create a metadata template for audio recordings.
    
    Returns:
        Metadata template dictionary
    """
    return {
        'file_info': {
            'filename': '',
            'filepath': '',
            'duration': None,
            'sample_rate': None,
            'bit_depth': None,
            'file_size': None
        },
        'recording_info': {
            'date_recorded': '',
            'location': '',
            'equipment': '',
            'microphone': '',
            'recorder': ''
        },
        'instrument_info': {
            'instrument': '',  # 'phin' or 'khaen'
            'instrument_subtype': '',
            'maker': '',
            'year_made': None,
            'materials': []
        },
        'performer_info': {
            'name': '',
            'age': None,
            'gender': '',
            'ethnicity': '',
            'location': '',
            'experience_years': None,
            'consent_given': False,
            'consent_date': ''
        },
        'performance_info': {
            'piece_title': '',
            'playing_style': '',
            'technique': '',
            'tempo': '',
            'key': '',
            'time_signature': '',
            'genre': '',
            'occasion': '',
            'cultural_context': ''
        },
        'annotations': {
            'onset_times': [],
            'segment_boundaries': [],
            'technique_labels': [],
            'quality_notes': '',
            'researcher_notes': ''
        },
        'ethics': {
            'cultural_attribution': '',
            'community_consent': False,
            'usage_restrictions': '',
            'attribution_required': True,
            'commercial_use_allowed': False
        }
    }


def validate_metadata(metadata: Dict) -> List[str]:
    """
    Validate metadata structure and required fields.
    
    Args:
        metadata: Metadata dictionary
        
    Returns:
        List of validation errors (empty if valid)
    """
    errors = []
    
    # Check required top-level sections
    required_sections = ['file_info', 'instrument_info', 'performer_info', 'ethics']
    for section in required_sections:
        if section not in metadata:
            errors.append(f"Missing required section: {section}")
    
    # Check required fields
    if 'file_info' in metadata:
        if 'filename' not in metadata['file_info'] or not metadata['file_info']['filename']:
            errors.append("Missing required field: file_info.filename")
    
    if 'instrument_info' in metadata:
        if 'instrument' not in metadata['instrument_info']:
            errors.append("Missing required field: instrument_info.instrument")
        elif metadata['instrument_info']['instrument'] not in ['phin', 'khaen']:
            errors.append("instrument_info.instrument must be 'phin' or 'khaen'")
    
    if 'performer_info' in metadata:
        if 'consent_given' not in metadata['performer_info']:
            errors.append("Missing required field: performer_info.consent_given")
        elif not metadata['performer_info']['consent_given']:
            errors.append("performer_info.consent_given must be True")
    
    if 'ethics' in metadata:
        if 'cultural_attribution' not in metadata['ethics']:
            errors.append("Missing required field: ethics.cultural_attribution")
    
    return errors


class ProgressTracker:
    """
    Simple progress tracker for long-running operations.
    """
    
    def __init__(self, total: int, description: str = "Processing"):
        """
        Initialize progress tracker.
        
        Args:
            total: Total number of items
            description: Description of the operation
        """
        self.total = total
        self.current = 0
        self.description = description
        self.logger = logging.getLogger(__name__)
    
    def update(self, increment: int = 1):
        """
        Update progress.
        
        Args:
            increment: Increment amount
        """
        self.current += increment
        progress = (self.current / self.total) * 100
        self.logger.info(f"{self.description}: {self.current}/{self.total} ({progress:.1f}%)")
    
    def finish(self):
        """Mark operation as completed."""
        self.logger.info(f"{self.description} completed: {self.current}/{self.total} items processed")