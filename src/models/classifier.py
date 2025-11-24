"""
Traditional music classifier for Isan instruments.

This module provides machine learning models for classifying
Phin and Khaen playing styles.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.pipeline import Pipeline
import joblib
import logging
from typing import Dict, List, Optional, Tuple, Union

logger = logging.getLogger(__name__)


class TraditionalMusicClassifier:
    """
    Classifier for traditional Isan music instruments and playing styles.
    
    Supports classification of:
    - Phin vs Khaen instruments
    - Different playing techniques
    - Performance styles
    """
    
    def __init__(self, model_type: str = 'random_forest'):
        """
        Initialize the classifier.
        
        Args:
            model_type: Type of model ('random_forest', 'gradient_boosting', 'svm', 'neural_network')
        """
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.is_trained = False
        self.classes = None
        
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the machine learning model based on model_type."""
        if self.model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            )
        elif self.model_type == 'gradient_boosting':
            self.model = GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=42
            )
        elif self.model_type == 'svm':
            self.model = SVC(
                kernel='rbf',
                C=1.0,
                gamma='scale',
                probability=True,
                random_state=42
            )
        elif self.model_type == 'neural_network':
            self.model = MLPClassifier(
                hidden_layer_sizes=(100, 50, 25),
                activation='relu',
                solver='adam',
                max_iter=500,
                random_state=42
            )
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
        
        # Create pipeline with scaling
        self.pipeline = Pipeline([
            ('scaler', self.scaler),
            ('classifier', self.model)
        ])
    
    def train(self, 
              X: Union[np.ndarray, pd.DataFrame], 
              y: Union[np.ndarray, pd.Series],
              test_size: float = 0.2,
              random_state: int = 42,
              cv: int = 5) -> Dict:
        """
        Train the classifier.
        
        Args:
            X: Feature matrix
            y: Target labels
            test_size: Proportion of data for testing
            random_state: Random seed
            cv: Number of cross-validation folds
            
        Returns:
            Dictionary with training results
        """
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Store classes
        self.classes = np.unique(y)
        
        # Train model
        self.pipeline.fit(X_train, y_train)
        self.is_trained = True
        
        # Make predictions
        y_pred = self.pipeline.predict(X_test)
        y_pred_proba = self.pipeline.predict_proba(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        cv_scores = cross_val_score(self.pipeline, X_train, y_train, cv=cv)
        
        results = {
            'accuracy': accuracy,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'classification_report': classification_report(y_test, y_pred),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'true_labels': y_test
        }
        
        logger.info(f"Model trained with accuracy: {accuracy:.3f}")
        logger.info(f"Cross-validation score: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")
        
        return results
    
    def predict(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """
        Make predictions on new data.
        
        Args:
            X: Feature matrix
            
        Returns:
            Predicted labels
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        return self.pipeline.predict(X)
    
    def predict_proba(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """
        Predict class probabilities.
        
        Args:
            X: Feature matrix
            
        Returns:
            Class probabilities
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        return self.pipeline.predict_proba(X)
    
    def evaluate(self, X: Union[np.ndarray, pd.DataFrame], y: Union[np.ndarray, pd.Series]) -> Dict:
        """
        Evaluate the model on test data.
        
        Args:
            X: Feature matrix
            y: True labels
            
        Returns:
            Dictionary with evaluation metrics
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before evaluation")
        
        y_pred = self.predict(X)
        accuracy = accuracy_score(y, y_pred)
        
        results = {
            'accuracy': accuracy,
            'classification_report': classification_report(y, y_pred),
            'confusion_matrix': confusion_matrix(y, y_pred)
        }
        
        return results
    
    def hyperparameter_tuning(self, 
                              X: Union[np.ndarray, pd.DataFrame], 
                              y: Union[np.ndarray, pd.Series],
                              param_grid: Optional[Dict] = None,
                              cv: int = 5,
                              n_jobs: int = -1) -> GridSearchCV:
        """
        Perform hyperparameter tuning using GridSearchCV.
        
        Args:
            X: Feature matrix
            y: Target labels
            param_grid: Parameter grid for tuning
            cv: Number of cross-validation folds
            n_jobs: Number of parallel jobs
            
        Returns:
            GridSearchCV object
        """
        if param_grid is None:
            if self.model_type == 'random_forest':
                param_grid = {
                    'classifier__n_estimators': [50, 100, 200],
                    'classifier__max_depth': [5, 10, 15, None],
                    'classifier__min_samples_split': [2, 5, 10]
                }
            elif self.model_type == 'gradient_boosting':
                param_grid = {
                    'classifier__n_estimators': [50, 100, 200],
                    'classifier__learning_rate': [0.01, 0.1, 0.2],
                    'classifier__max_depth': [3, 5, 7]
                }
            elif self.model_type == 'svm':
                param_grid = {
                    'classifier__C': [0.1, 1, 10],
                    'classifier__gamma': ['scale', 'auto', 0.001, 0.01],
                    'classifier__kernel': ['rbf', 'linear']
                }
            elif self.model_type == 'neural_network':
                param_grid = {
                    'classifier__hidden_layer_sizes': [(50,), (100,), (100, 50), (100, 50, 25)],
                    'classifier__activation': ['relu', 'tanh'],
                    'classifier__learning_rate_init': [0.001, 0.01, 0.1]
                }
        
        grid_search = GridSearchCV(
            self.pipeline, param_grid, cv=cv, n_jobs=n_jobs, verbose=1
        )
        grid_search.fit(X, y)
        
        logger.info(f"Best parameters: {grid_search.best_params_}")
        logger.info(f"Best cross-validation score: {grid_search.best_score_:.3f}")
        
        return grid_search
    
    def save_model(self, filepath: str):
        """
        Save the trained model to disk.
        
        Args:
            filepath: Path to save the model
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        joblib.dump({
            'pipeline': self.pipeline,
            'model_type': self.model_type,
            'classes': self.classes,
            'is_trained': self.is_trained
        }, filepath)
        
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """
        Load a trained model from disk.
        
        Args:
            filepath: Path to the saved model
        """
        model_data = joblib.load(filepath)
        
        self.pipeline = model_data['pipeline']
        self.model_type = model_data['model_type']
        self.classes = model_data['classes']
        self.is_trained = model_data['is_trained']
        
        logger.info(f"Model loaded from {filepath}")
    
    def get_feature_importance(self) -> Optional[pd.Series]:
        """
        Get feature importance scores.
        
        Returns:
            Series with feature importance scores
        """
        if not self.is_trained:
            return None
        
        if hasattr(self.model, 'feature_importances_'):
            return pd.Series(self.model.feature_importances_)
        elif hasattr(self.model, 'coef_'):
            return pd.Series(np.abs(self.model.coef_[0]))
        else:
            return None


class InstrumentClassifier(TraditionalMusicClassifier):
    """
    Specialized classifier for instrument recognition (Phin vs Khaen).
    """
    
    def __init__(self, model_type: str = 'random_forest'):
        """
        Initialize the instrument classifier.
        
        Args:
            model_type: Type of model to use
        """
        super().__init__(model_type)
        self.classification_type = 'instrument'


class PlayingStyleClassifier(TraditionalMusicClassifier):
    """
    Specialized classifier for playing style recognition.
    """
    
    def __init__(self, model_type: str = 'random_forest'):
        """
        Initialize the playing style classifier.
        
        Args:
            model_type: Type of model to use
        """
        super().__init__(model_type)
        self.classification_type = 'playing_style'