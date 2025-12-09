"""
evaluate.py - Model evaluation and interpretability for phishing URL classifier.

This module provides:
- Comprehensive evaluation metrics (accuracy, precision, recall, F1, ROC-AUC, PR-AUC)
- Confusion matrix visualization
- Model interpretability (top features for linear models)
- Error analysis capabilities

Usage:
    python src/evaluate.py --model models/phishing_url_pipeline.joblib --data models/test_data.csv
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve
)

# Add parent directory for imports
sys.path.insert(0, str(Path(__file__).parent.parent))


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_model(model_path: str):
    """Load the trained pipeline from disk."""
    logger.info(f"Loading model from {model_path}")
    return joblib.load(model_path)


def load_test_data(data_path: str) -> pd.DataFrame:
    """Load test data from CSV."""
    logger.info(f"Loading test data from {data_path}")
    return pd.read_csv(data_path)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: Optional[np.ndarray] = None) -> Dict[str, float]:
    """
    Compute comprehensive evaluation metrics.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        y_prob: Predicted probabilities for positive class (optional)

    Returns:
        Dictionary of metric names to values
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, pos_label=1),
        'recall': recall_score(y_true, y_pred, pos_label=1),
        'f1': f1_score(y_true, y_pred, pos_label=1),
        'precision_legitimate': precision_score(y_true, y_pred, pos_label=0),
        'recall_legitimate': recall_score(y_true, y_pred, pos_label=0),
        'f1_legitimate': f1_score(y_true, y_pred, pos_label=0),
    }

    if y_prob is not None:
        metrics['roc_auc'] = roc_auc_score(y_true, y_prob)
        metrics['pr_auc'] = average_precision_score(y_true, y_prob)

    return metrics


def print_evaluation_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    target_names: List[str] = ['legitimate', 'phishing']
):
    """
    Print comprehensive evaluation report.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        y_prob: Predicted probabilities (optional)
        target_names: Names for each class
    """
    print("\n" + "=" * 60)
    print("EVALUATION REPORT")
    print("=" * 60)

    # Classification report
    print("\nClassification Report:")
    print("-" * 40)
    print(classification_report(y_true, y_pred, target_names=target_names))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    print("\nConfusion Matrix:")
    print("-" * 40)
    print(f"                  Predicted")
    print(f"                  {target_names[0]:12} {target_names[1]:12}")
    print(f"Actual {target_names[0]:10} {cm[0][0]:12} {cm[0][1]:12}")
    print(f"       {target_names[1]:10} {cm[1][0]:12} {cm[1][1]:12}")

    # Additional metrics
    print("\nDetailed Metrics:")
    print("-" * 40)
    metrics = compute_metrics(y_true, y_pred, y_prob)
    for name, value in metrics.items():
        print(f"  {name:25}: {value:.4f}")

    # Phishing detection specific metrics
    print("\nPhishing Detection Summary:")
    print("-" * 40)
    tn, fp, fn, tp = cm.ravel()
    print(f"  True Positives (correctly caught phishing):  {tp}")
    print(f"  False Negatives (missed phishing):           {fn}")
    print(f"  False Positives (false alarms):              {fp}")
    print(f"  True Negatives (correctly passed legit):     {tn}")

    if tp + fn > 0:
        detection_rate = tp / (tp + fn)
        print(f"\n  Phishing Detection Rate: {detection_rate:.2%}")
        print(f"  (Percentage of actual phishing URLs correctly identified)")

    if tp + fp > 0:
        precision = tp / (tp + fp)
        print(f"  Phishing Precision: {precision:.2%}")
        print(f"  (Percentage of flagged URLs that are actually phishing)")


def get_feature_names(pipeline) -> List[str]:
    """
    Extract feature names from the pipeline.

    Args:
        pipeline: Trained sklearn pipeline

    Returns:
        List of feature names
    """
    feature_names = []

    try:
        # Get the ColumnTransformer
        column_transformer = pipeline.named_steps['features']

        for name, transformer, columns in column_transformer.transformers_:
            if name == 'remainder':
                continue

            if hasattr(transformer, 'get_feature_names_out'):
                names = transformer.get_feature_names_out()
                feature_names.extend([f"{name}__{n}" for n in names])
            elif hasattr(transformer, 'named_steps'):
                # Pipeline - look for the extractor
                for step_name, step in transformer.named_steps.items():
                    if hasattr(step, 'get_feature_names_out'):
                        names = step.get_feature_names_out()
                        feature_names.extend([f"{name}__{n}" for n in names])
                        break
            else:
                # For TfidfVectorizer directly
                if hasattr(transformer, 'get_feature_names_out'):
                    names = transformer.get_feature_names_out()
                    feature_names.extend([f"{name}__{n}" for n in names])
    except Exception as e:
        logger.warning(f"Could not extract feature names: {e}")

    return feature_names


def get_top_features(
    pipeline,
    n_top: int = 20,
    class_idx: int = 1
) -> Tuple[List[Tuple[str, float]], List[Tuple[str, float]]]:
    """
    Get top positive and negative features for linear models.

    For phishing classification:
    - Positive features: Most indicative of phishing (class 1)
    - Negative features: Most indicative of legitimate (class 0)

    Args:
        pipeline: Trained sklearn pipeline
        n_top: Number of top features to return
        class_idx: Class index (1 for phishing)

    Returns:
        Tuple of (positive_features, negative_features)
    """
    try:
        # Get classifier coefficients
        classifier = pipeline.named_steps['classifier']

        if hasattr(classifier, 'coef_'):
            coef = classifier.coef_.ravel()
        elif hasattr(classifier, 'calibrated_classifiers_'):
            # CalibratedClassifierCV
            coef = classifier.calibrated_classifiers_[0].estimator.coef_.ravel()
        else:
            logger.warning("Classifier does not have coefficients")
            return [], []

        # Get feature names
        feature_names = get_feature_names(pipeline)

        if len(feature_names) != len(coef):
            logger.warning(f"Feature name count ({len(feature_names)}) doesn't match coefficient count ({len(coef)})")
            # Try to use indices
            feature_names = [f"feature_{i}" for i in range(len(coef))]

        # Sort by coefficient value
        sorted_indices = np.argsort(coef)

        # Top positive (phishing indicators)
        positive_indices = sorted_indices[-n_top:][::-1]
        positive_features = [(feature_names[i], coef[i]) for i in positive_indices]

        # Top negative (legitimate indicators)
        negative_indices = sorted_indices[:n_top]
        negative_features = [(feature_names[i], coef[i]) for i in negative_indices]

        return positive_features, negative_features

    except Exception as e:
        logger.warning(f"Could not extract top features: {e}")
        return [], []


def print_interpretability_report(pipeline, n_top: int = 15):
    """
    Print model interpretability report showing top features.

    Args:
        pipeline: Trained sklearn pipeline
        n_top: Number of top features to show
    """
    print("\n" + "=" * 60)
    print("MODEL INTERPRETABILITY")
    print("=" * 60)

    positive_features, negative_features = get_top_features(pipeline, n_top=n_top)

    if not positive_features:
        print("\nCould not extract feature importances.")
        return

    print(f"\nTop {n_top} Features Indicating PHISHING (coefficient > 0):")
    print("-" * 50)
    for i, (name, coef) in enumerate(positive_features, 1):
        # Clean up feature name for display
        display_name = name.replace('url_tfidf__', 'ngram:')
        display_name = display_name.replace('url_numeric__', 'numeric:')
        print(f"  {i:2}. {display_name:40} {coef:+.4f}")

    print(f"\nTop {n_top} Features Indicating LEGITIMATE (coefficient < 0):")
    print("-" * 50)
    for i, (name, coef) in enumerate(negative_features, 1):
        display_name = name.replace('url_tfidf__', 'ngram:')
        display_name = display_name.replace('url_numeric__', 'numeric:')
        print(f"  {i:2}. {display_name:40} {coef:+.4f}")


def analyze_errors(
    pipeline,
    X_test: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_samples: int = 10
):
    """
    Analyze misclassified samples for debugging.

    Args:
        pipeline: Trained pipeline
        X_test: Test features
        y_true: Ground truth labels
        y_pred: Predicted labels
        n_samples: Number of error samples to show
    """
    print("\n" + "=" * 60)
    print("ERROR ANALYSIS")
    print("=" * 60)

    # Find errors
    errors_mask = y_true != y_pred

    if not errors_mask.any():
        print("\nNo errors found - perfect classification!")
        return

    error_indices = np.where(errors_mask)[0]

    # False Positives (legitimate flagged as phishing)
    fp_mask = (y_true == 0) & (y_pred == 1)
    fp_indices = np.where(fp_mask)[0]

    # False Negatives (phishing missed)
    fn_mask = (y_true == 1) & (y_pred == 0)
    fn_indices = np.where(fn_mask)[0]

    print(f"\nTotal Errors: {len(error_indices)}")
    print(f"  False Positives (legitimate flagged as phishing): {len(fp_indices)}")
    print(f"  False Negatives (phishing missed): {len(fn_indices)}")

    # Show sample errors
    if len(fn_indices) > 0:
        print(f"\nSample MISSED PHISHING URLs (False Negatives):")
        print("-" * 50)
        for i in fn_indices[:min(n_samples, len(fn_indices))]:
            url = X_test.iloc[i]['url'] if isinstance(X_test, pd.DataFrame) else X_test[i]
            print(f"  {url[:80]}...")

    if len(fp_indices) > 0:
        print(f"\nSample FALSE ALARMS (False Positives):")
        print("-" * 50)
        for i in fp_indices[:min(n_samples, len(fp_indices))]:
            url = X_test.iloc[i]['url'] if isinstance(X_test, pd.DataFrame) else X_test[i]
            print(f"  {url[:80]}...")


def evaluate_model(
    pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    show_interpretability: bool = True,
    show_errors: bool = True
) -> Dict[str, float]:
    """
    Complete model evaluation.

    Args:
        pipeline: Trained pipeline
        X_test: Test features
        y_test: Test labels
        show_interpretability: Show feature importance analysis
        show_errors: Show error analysis

    Returns:
        Dictionary of metrics
    """
    logger.info("Evaluating model...")

    # Get predictions
    y_pred = pipeline.predict(X_test)

    # Get probabilities if available
    y_prob = None
    if hasattr(pipeline, 'predict_proba'):
        try:
            y_prob = pipeline.predict_proba(X_test)[:, 1]
        except Exception:
            pass

    # Print evaluation report
    print_evaluation_report(y_test.values, y_pred, y_prob)

    # Interpretability
    if show_interpretability:
        print_interpretability_report(pipeline)

    # Error analysis
    if show_errors:
        analyze_errors(pipeline, X_test, y_test.values, y_pred)

    # Return metrics
    return compute_metrics(y_test.values, y_pred, y_prob)


def predict_single(pipeline, url: str, email_subject: str = '', email_body: str = '') -> Dict[str, Any]:
    """
    Make prediction on a single URL.

    Args:
        pipeline: Trained pipeline
        url: URL to classify
        email_subject: Optional email subject
        email_body: Optional email body

    Returns:
        Dictionary with prediction results
    """
    # Create DataFrame with single sample
    data = {'url': [url]}
    if email_subject or email_body:
        data['email_subject'] = [email_subject]
        data['email_body'] = [email_body]

    df = pd.DataFrame(data)

    # Get prediction
    pred = pipeline.predict(df)[0]

    # Get probability if available
    prob = None
    if hasattr(pipeline, 'predict_proba'):
        try:
            prob = pipeline.predict_proba(df)[0, 1]
        except Exception:
            pass

    return {
        'url': url,
        'is_phishing': bool(pred),
        'label': int(pred),
        'phishing_probability': float(prob) if prob is not None else None,
        'confidence': float(max(prob, 1-prob)) if prob is not None else None
    }


def main():
    """Main evaluation script."""
    parser = argparse.ArgumentParser(description='Evaluate phishing URL classifier')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model')
    parser.add_argument('--data', type=str, required=True, help='Path to test data CSV')
    parser.add_argument('--no-interpretability', action='store_true', help='Skip interpretability analysis')
    parser.add_argument('--no-errors', action='store_true', help='Skip error analysis')
    parser.add_argument('--test-url', type=str, help='Test single URL prediction')
    args = parser.parse_args()

    # Load model
    pipeline = load_model(args.model)

    # Test single URL if provided
    if args.test_url:
        print("\nSingle URL Prediction:")
        print("-" * 40)
        result = predict_single(pipeline, args.test_url)
        for key, value in result.items():
            print(f"  {key}: {value}")
        return

    # Load test data
    test_df = load_test_data(args.data)

    # Prepare features
    feature_cols = ['url']
    if 'email_subject' in test_df.columns:
        feature_cols.append('email_subject')
    if 'email_body' in test_df.columns:
        feature_cols.append('email_body')

    X_test = test_df[feature_cols]
    y_test = test_df['label']

    # Evaluate
    metrics = evaluate_model(
        pipeline,
        X_test,
        y_test,
        show_interpretability=not args.no_interpretability,
        show_errors=not args.no_errors
    )

    logger.info("Evaluation complete!")


if __name__ == '__main__':
    main()
