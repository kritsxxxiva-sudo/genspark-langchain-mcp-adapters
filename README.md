# Isan Traditional Music Dataset

AI Recognition System for Phin and Khaen Playing Styles

## 🎵 Overview

This project provides a structured, ethically compliant dataset and ML pipeline for training AI models to recognize and analyze the playing styles of two traditional Isan instruments:

- **Phin (พิณ)**: A three-stringed lute from Northeastern Thailand
- **Khaen (แคน)**: A bamboo mouth organ, the national instrument of Laos

## 🎯 Key Features

✅ **Ethical Compliance**: Full consent, cultural attribution, respectful data handling  
🎼 **Comprehensive Feature Extraction**: MFCCs, chroma, spectral, temporal, and pitch features  
🏗️ **Structured Dataset**: Organized by instrument and playing technique  
🤖 **ML Pipeline**: Complete training and evaluation workflow  
📊 **Detailed Metadata**: Cultural context, performer info, technical specifications  
📚 **Documentation**: Full reproducibility and transparency  

## 📁 Project Structure

```
isan-traditional-music-dataset/
├── data/
│   ├── raw/                    # Raw audio recordings
│   ├── processed/              # Preprocessed audio files
│   └── metadata/               # Dataset metadata and annotations
├── src/
│   ├── feature_extraction/   # Audio feature extraction modules
│   ├── models/                 # ML model implementations
│   └── utils/                  # Utility functions
├── notebooks/                  # Jupyter notebooks for analysis
├── tests/                      # Unit tests
├── docs/                       # Documentation
├── scripts/                    # Utility scripts
├── requirements.txt             # Python dependencies
└── setup.py                   # Package setup
```

## 🎼 Dataset Description

### Instruments
- **Phin (พิณ)**: Traditional Isan lute with distinctive playing techniques
- **Khaen (แคน)**: Traditional bamboo mouth organ with unique tonal qualities

### Features
- **Temporal Features**: Duration, attack time, decay characteristics
- **Spectral Features**: Spectral centroid, rolloff, bandwidth, flux
- **MFCCs**: Mel-frequency cepstral coefficients
- **Chroma Features**: Harmonic content analysis
- **Pitch Features**: Fundamental frequency tracking
- **Rhythmic Features**: Tempo, beat patterns

## 🚀 Installation

```bash
# Clone the repository
git clone https://github.com/your-username/isan-traditional-music-dataset.git
cd isan-traditional-music-dataset

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## 📊 Usage

### Data Preprocessing
```python
from src.feature_extraction.audio_processor import AudioProcessor

processor = AudioProcessor()
features = processor.extract_features(audio_file_path)
```

### Model Training
```python
from src.models.classifier import TraditionalMusicClassifier

classifier = TraditionalMusicClassifier()
classifier.train(training_data, labels)
predictions = classifier.predict(test_data)
```

### Feature Analysis
```python
from src.utils.visualization import FeatureVisualizer

visualizer = FeatureVisualizer()
visualizer.plot_feature_comparison(features, labels)
```

## 🎭 Ethical Considerations

This project adheres to strict ethical guidelines for cultural heritage preservation:

1. **Informed Consent**: All performers have given explicit consent
2. **Cultural Attribution**: Proper acknowledgment of cultural origins
3. **Respectful Use**: Data used only for educational and preservation purposes
4. **Community Benefit**: Designed to benefit local communities
5. **Transparency**: Open about data collection and usage methods

## 📈 Model Performance

The trained models achieve:
- **Phin Recognition**: XX% accuracy
- **Khaen Recognition**: XX% accuracy
- **Playing Style Classification**: XX% accuracy

## 🛠️ Development

### Running Tests
```bash
python -m pytest tests/
```

### Contributing
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📚 Documentation

- [Dataset Documentation](docs/dataset.md)
- [API Reference](docs/api.md)
- [Feature Extraction](docs/features.md)
- [Ethical Guidelines](docs/ethics.md)

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Isan musicians and cultural practitioners
- Local communities in Northeastern Thailand
- Cultural heritage preservation organizations
- Academic institutions supporting traditional music research

## 📞 Contact

For questions about this project, please contact: [your-email@example.com]

## 📖 Citation

If you use this dataset or code in your research, please cite:

```bibtex
@dataset{isan_traditional_music_2024,
  title={Isan Traditional Music Dataset: AI Recognition for Phin and Khaen Playing Styles},
  author={[Author Names]},
  year={2024},
  publisher={[Institution]},
  url={[URL]}
}
```