"""
Phishing URL Classification System

This package provides an end-to-end solution for detecting phishing URLs
using machine learning.

Modules:
    features: URL feature extraction and transformation
    train: Model training pipeline
    evaluate: Model evaluation and interpretability
    serve: FastAPI inference service
"""

__version__ = '1.0.0'
__author__ = 'Phishing Detection Team'

from .features import (
    URLFeatureExtractor,
    EmailFeatureExtractor,
    compute_handcrafted_features,
    extract_url_components
)

__all__ = [
    'URLFeatureExtractor',
    'EmailFeatureExtractor',
    'compute_handcrafted_features',
    'extract_url_components'
]
