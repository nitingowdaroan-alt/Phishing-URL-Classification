"""
train.py - Training pipeline for phishing URL classification.

This module handles:
- Data loading and preprocessing
- Train/test splitting with stratification
- Building scikit-learn pipelines with ColumnTransformer
- Baseline model training
- Hyperparameter tuning with cross-validation
- Model persistence

Usage:
    python src/train.py --data data/urls.csv --output models/

Design Decisions:
- Uses character n-grams TF-IDF on URLs to capture lexical patterns
- Combines numeric handcrafted features with text features
- LogisticRegression provides interpretability and handles sparse data well
- Stratified split ensures balanced class distribution in train/test
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Tuple, Optional, Dict, Any

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack, issparse
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold
)
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

# Add parent directory for imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.features import URLFeatureExtractor, EmailFeatureExtractor


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_data(filepath: str) -> pd.DataFrame:
    """
    Load and validate the dataset from CSV.

    Expected columns:
    - url (required): The URL string
    - label (required): 0 = legitimate, 1 = phishing
    - email_subject (optional): Email subject line
    - email_body (optional): Email body text

    Args:
        filepath: Path to the CSV file

    Returns:
        Loaded and validated DataFrame
    """
    logger.info(f"Loading data from {filepath}")
    df = pd.read_csv(filepath)

    # Validate required columns
    required_cols = ['url', 'label']
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    logger.info(f"Loaded {len(df)} samples")
    return df


def preprocess_data(df: pd.DataFrame, random_state: int = 42) -> pd.DataFrame:
    """
    Preprocess the dataset.

    Steps:
    1. Normalize labels to 0/1
    2. Drop duplicates
    3. Handle missing values
    4. Shuffle with fixed seed

    Args:
        df: Raw DataFrame
        random_state: Random seed for shuffling

    Returns:
        Preprocessed DataFrame
    """
    logger.info("Preprocessing data...")

    # Make a copy to avoid modifying original
    df = df.copy()

    # Normalize labels to 0/1
    # Handle various label formats: 0/1, 'phishing'/'legitimate', True/False
    label_map = {
        'phishing': 1, 'legitimate': 0, 'legit': 0,
        'malicious': 1, 'benign': 0, 'safe': 0,
        True: 1, False: 0, 'true': 1, 'false': 0,
        '1': 1, '0': 0, 1: 1, 0: 0
    }

    if df['label'].dtype == object:
        df['label'] = df['label'].str.lower().map(label_map)
    else:
        df['label'] = df['label'].map(label_map).fillna(df['label'])

    df['label'] = df['label'].astype(int)

    # Validate labels are binary
    unique_labels = df['label'].unique()
    if not set(unique_labels).issubset({0, 1}):
        raise ValueError(f"Labels must be 0 or 1, found: {unique_labels}")

    # Drop duplicates based on URL
    initial_count = len(df)
    df = df.drop_duplicates(subset=['url'], keep='first')
    dropped = initial_count - len(df)
    if dropped > 0:
        logger.info(f"Dropped {dropped} duplicate URLs")

    # Handle missing URLs
    df = df.dropna(subset=['url'])

    # Fill missing optional columns
    if 'email_subject' in df.columns:
        df['email_subject'] = df['email_subject'].fillna('')
    if 'email_body' in df.columns:
        df['email_body'] = df['email_body'].fillna('')

    # Shuffle dataset
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)

    logger.info(f"After preprocessing: {len(df)} samples")
    logger.info(f"Class distribution: {df['label'].value_counts().to_dict()}")

    return df


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data into train and test sets with stratification.

    Stratification ensures both sets have the same proportion of
    phishing/legitimate samples, which is critical for imbalanced datasets.

    Args:
        df: Preprocessed DataFrame
        test_size: Proportion for test set
        random_state: Random seed

    Returns:
        Tuple of (train_df, test_df)
    """
    logger.info(f"Splitting data: {1-test_size:.0%} train, {test_size:.0%} test")

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df['label'],
        random_state=random_state
    )

    logger.info(f"Train set: {len(train_df)} samples")
    logger.info(f"Test set: {len(test_df)} samples")

    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def build_pipeline(
    include_email_features: bool = False,
    classifier: str = 'logistic',
    balanced: bool = True
) -> Pipeline:
    """
    Build the complete ML pipeline using ColumnTransformer.

    Pipeline structure:
    1. URL Features:
       - Handcrafted numeric features (scaled)
       - Character n-gram TF-IDF on URL text
    2. Optional Email Features:
       - Handcrafted features from subject/body
       - Word-level TF-IDF on email text
    3. Classifier (LogisticRegression or LinearSVC)

    Args:
        include_email_features: Whether to include email-based features
        classifier: 'logistic' or 'svm'
        balanced: Use class weights to handle imbalance

    Returns:
        Scikit-learn Pipeline
    """
    logger.info("Building ML pipeline...")

    # Define feature extraction for URL
    # 1. Numeric handcrafted features with scaling
    numeric_transformer = Pipeline([
        ('extract', URLFeatureExtractor()),
        ('impute', SimpleImputer(strategy='constant', fill_value=0)),
        ('scale', StandardScaler())
    ])

    # 2. Character-level TF-IDF on URL text
    # Character n-grams capture lexical patterns like suspicious character sequences
    url_tfidf = TfidfVectorizer(
        analyzer='char_wb',  # Word boundary-aware character n-grams
        ngram_range=(3, 5),  # Trigrams to 5-grams
        max_features=5000,   # Limit vocabulary size
        min_df=2,            # Ignore very rare n-grams
        sublinear_tf=True,   # Apply log scaling to term frequencies
        dtype=np.float32     # Memory efficiency
    )

    # Build transformers list
    transformers = [
        ('url_numeric', numeric_transformer, ['url']),
        ('url_tfidf', url_tfidf, 'url')
    ]

    # Optional: Add email features
    if include_email_features:
        email_numeric = Pipeline([
            ('extract', EmailFeatureExtractor()),
            ('impute', SimpleImputer(strategy='constant', fill_value=0)),
            ('scale', StandardScaler())
        ])

        email_tfidf = TfidfVectorizer(
            analyzer='word',
            ngram_range=(1, 2),
            max_features=3000,
            min_df=2,
            sublinear_tf=True,
            stop_words='english'
        )

        transformers.extend([
            ('email_numeric', email_numeric, ['email_subject', 'email_body']),
            ('email_subject_tfidf', email_tfidf, 'email_subject')
        ])

    # Combine all features
    feature_union = ColumnTransformer(
        transformers=transformers,
        remainder='drop',
        sparse_threshold=0.3
    )

    # Choose classifier
    class_weight = 'balanced' if balanced else None

    if classifier == 'logistic':
        clf = LogisticRegression(
            class_weight=class_weight,
            max_iter=1000,
            solver='saga',      # Works well with sparse data
            penalty='l2',       # L2 regularization
            C=1.0,
            random_state=42,
            n_jobs=-1
        )
    elif classifier == 'svm':
        # LinearSVC wrapped with calibration for probability estimates
        base_svm = LinearSVC(
            class_weight=class_weight,
            max_iter=2000,
            C=1.0,
            random_state=42
        )
        clf = CalibratedClassifierCV(base_svm, cv=3, method='isotonic')
    else:
        raise ValueError(f"Unknown classifier: {classifier}")

    # Build complete pipeline
    pipeline = Pipeline([
        ('features', feature_union),
        ('classifier', clf)
    ])

    logger.info(f"Pipeline built with {classifier} classifier")
    return pipeline


def train_baseline(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series
) -> Pipeline:
    """
    Train the baseline model.

    Args:
        pipeline: The ML pipeline
        X_train: Training features
        y_train: Training labels

    Returns:
        Fitted pipeline
    """
    logger.info("Training baseline model...")
    pipeline.fit(X_train, y_train)
    logger.info("Baseline training complete")
    return pipeline


def tune_hyperparameters(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    search_method: str = 'random',
    n_iter: int = 20,
    cv: int = 5
) -> Tuple[Pipeline, Dict[str, Any]]:
    """
    Perform hyperparameter tuning with cross-validation.

    Searches over:
    - TF-IDF parameters: ngram_range, min_df, max_features
    - Classifier parameters: C (regularization strength)

    Optimizes F1 score for the phishing class (label=1).

    Args:
        pipeline: The ML pipeline
        X_train: Training features
        y_train: Training labels
        search_method: 'grid' or 'random'
        n_iter: Number of iterations for random search
        cv: Number of cross-validation folds

    Returns:
        Tuple of (best_pipeline, best_params)
    """
    logger.info(f"Starting hyperparameter tuning ({search_method} search)...")

    # Define parameter grid
    param_grid = {
        # TF-IDF parameters
        'features__url_tfidf__ngram_range': [(2, 4), (3, 5), (3, 6)],
        'features__url_tfidf__min_df': [1, 2, 5],
        'features__url_tfidf__max_features': [3000, 5000, 8000],

        # Classifier parameters (for LogisticRegression)
        'classifier__C': [0.01, 0.1, 1.0, 10.0]
    }

    # Use stratified k-fold
    stratified_cv = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

    # Choose search method
    if search_method == 'grid':
        search = GridSearchCV(
            pipeline,
            param_grid,
            cv=stratified_cv,
            scoring='f1',  # Optimize F1 for phishing class
            n_jobs=-1,
            verbose=1,
            refit=True
        )
    else:
        search = RandomizedSearchCV(
            pipeline,
            param_grid,
            n_iter=n_iter,
            cv=stratified_cv,
            scoring='f1',
            n_jobs=-1,
            verbose=1,
            random_state=42,
            refit=True
        )

    search.fit(X_train, y_train)

    logger.info(f"Best CV score: {search.best_score_:.4f}")
    logger.info(f"Best parameters: {search.best_params_}")

    return search.best_estimator_, search.best_params_


def save_model(pipeline: Pipeline, output_dir: str, filename: str = 'phishing_url_pipeline.joblib'):
    """
    Save the trained pipeline to disk.

    Args:
        pipeline: Trained pipeline
        output_dir: Output directory
        filename: Model filename
    """
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    joblib.dump(pipeline, filepath)
    logger.info(f"Model saved to {filepath}")


def main():
    """Main training script."""
    parser = argparse.ArgumentParser(description='Train phishing URL classifier')
    parser.add_argument('--data', type=str, required=True, help='Path to CSV data file')
    parser.add_argument('--output', type=str, default='models/', help='Output directory for model')
    parser.add_argument('--classifier', type=str, default='logistic', choices=['logistic', 'svm'])
    parser.add_argument('--tune', action='store_true', help='Perform hyperparameter tuning')
    parser.add_argument('--search', type=str, default='random', choices=['grid', 'random'])
    parser.add_argument('--n-iter', type=int, default=20, help='Iterations for random search')
    parser.add_argument('--test-size', type=float, default=0.2, help='Test set proportion')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--include-email', action='store_true', help='Include email features')
    args = parser.parse_args()

    # Load and preprocess data
    df = load_data(args.data)
    df = preprocess_data(df, random_state=args.seed)

    # Check for email columns
    has_email = 'email_subject' in df.columns or 'email_body' in df.columns
    include_email = args.include_email and has_email

    if args.include_email and not has_email:
        logger.warning("Email features requested but no email columns found in data")

    # Split data
    train_df, test_df = split_data(df, test_size=args.test_size, random_state=args.seed)

    # Prepare features and labels
    feature_cols = ['url']
    if include_email:
        feature_cols.extend(['email_subject', 'email_body'])

    X_train = train_df[feature_cols]
    y_train = train_df['label']
    X_test = test_df[feature_cols]
    y_test = test_df['label']

    # Build pipeline
    pipeline = build_pipeline(
        include_email_features=include_email,
        classifier=args.classifier,
        balanced=True
    )

    # Train or tune
    if args.tune:
        pipeline, best_params = tune_hyperparameters(
            pipeline, X_train, y_train,
            search_method=args.search,
            n_iter=args.n_iter
        )
    else:
        pipeline = train_baseline(pipeline, X_train, y_train)

    # Save model
    save_model(pipeline, args.output)

    # Save test data for evaluation
    test_df.to_csv(os.path.join(args.output, 'test_data.csv'), index=False)
    logger.info(f"Test data saved to {args.output}/test_data.csv")

    logger.info("Training complete!")


if __name__ == '__main__':
    main()
