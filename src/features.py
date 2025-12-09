"""
features.py - Feature extraction module for phishing URL classification.

This module provides comprehensive feature extraction from URLs including:
- Structural features (length, counts, patterns)
- Domain-based features (subdomains, TLD, IP detection)
- Lexical features (character distributions, special characters)
- Suspicious pattern detection (shorteners, @ symbols, etc.)

The module is designed to work with scikit-learn pipelines via custom transformers.
"""

import re
import ipaddress
from typing import Optional, List, Dict, Any, Union
from urllib.parse import urlparse, parse_qs, unquote

import numpy as np
import pandas as pd
import tldextract
from sklearn.base import BaseEstimator, TransformerMixin


# Known URL shorteners that are commonly used in phishing attacks
KNOWN_SHORTENERS = {
    'bit.ly', 'tinyurl.com', 'goo.gl', 't.co', 'ow.ly', 'is.gd',
    'buff.ly', 'adf.ly', 'bit.do', 'mcaf.ee', 'su.pr', 'yourls.org',
    'short.io', 'cutt.ly', 'rebrand.ly', 'shorte.st', 'tiny.cc',
    'bc.vc', 'j.mp', 'v.gd', 'tr.im', 'clck.ru', 'qps.ru'
}

# Suspicious keywords often found in phishing URLs
SUSPICIOUS_KEYWORDS = {
    'login', 'signin', 'sign-in', 'log-in', 'account', 'secure', 'update',
    'verify', 'verification', 'confirm', 'banking', 'password', 'credential',
    'suspend', 'suspended', 'locked', 'unlock', 'expire', 'expired', 'urgent',
    'alert', 'warning', 'paypal', 'amazon', 'apple', 'microsoft', 'google',
    'facebook', 'netflix', 'dropbox', 'icloud', 'wallet', 'bitcoin', 'crypto'
}

# Suspicious TLDs often associated with phishing
SUSPICIOUS_TLDS = {
    'tk', 'ml', 'ga', 'cf', 'gq', 'xyz', 'top', 'pw', 'cc', 'club',
    'work', 'date', 'racing', 'win', 'bid', 'stream', 'download',
    'loan', 'click', 'link', 'review', 'country', 'kim', 'cricket'
}


def is_ip_address(domain: str) -> bool:
    """Check if the domain is an IP address instead of a hostname."""
    try:
        ipaddress.ip_address(domain)
        return True
    except ValueError:
        return False


def extract_url_components(url: str) -> Dict[str, Any]:
    """
    Extract and parse URL components using urllib.parse and tldextract.

    Args:
        url: The URL string to parse

    Returns:
        Dictionary containing parsed URL components
    """
    # Ensure URL has a scheme for proper parsing
    if not url.startswith(('http://', 'https://', 'ftp://')):
        url = 'http://' + url

    try:
        parsed = urlparse(url)
        extracted = tldextract.extract(url)
    except Exception:
        # Return empty components for malformed URLs
        return {
            'scheme': '',
            'netloc': '',
            'path': '',
            'query': '',
            'fragment': '',
            'domain': '',
            'subdomain': '',
            'suffix': '',
            'registered_domain': ''
        }

    return {
        'scheme': parsed.scheme or '',
        'netloc': parsed.netloc or '',
        'path': parsed.path or '',
        'query': parsed.query or '',
        'fragment': parsed.fragment or '',
        'domain': extracted.domain or '',
        'subdomain': extracted.subdomain or '',
        'suffix': extracted.suffix or '',
        'registered_domain': extracted.registered_domain or ''
    }


def compute_handcrafted_features(url: str) -> Dict[str, Union[int, float]]:
    """
    Compute numeric handcrafted features from a URL.

    These features capture structural and statistical properties of URLs
    that are indicative of phishing attempts.

    Args:
        url: The URL string to analyze

    Returns:
        Dictionary of feature names to numeric values
    """
    components = extract_url_components(url)

    # Decode URL for accurate analysis
    try:
        decoded_url = unquote(url)
    except Exception:
        decoded_url = url

    features = {}

    # === Length-based features ===
    features['url_length'] = len(url)
    features['domain_length'] = len(components['domain'])
    features['path_length'] = len(components['path'])
    features['query_length'] = len(components['query'])
    features['subdomain_length'] = len(components['subdomain'])

    # === Count-based features ===
    features['num_dots'] = url.count('.')
    features['num_hyphens'] = url.count('-')
    features['num_underscores'] = url.count('_')
    features['num_slashes'] = url.count('/')
    features['num_digits'] = sum(c.isdigit() for c in url)
    features['num_params'] = len(parse_qs(components['query']))
    features['num_fragments'] = 1 if components['fragment'] else 0
    features['num_subdomains'] = len(components['subdomain'].split('.')) if components['subdomain'] else 0

    # === Special character features ===
    features['has_at_symbol'] = 1 if '@' in url else 0
    features['has_double_slash'] = 1 if '//' in url[8:] else 0  # Exclude protocol
    features['has_https_in_path'] = 1 if 'https' in components['path'].lower() else 0
    features['has_http_in_path'] = 1 if 'http' in components['path'].lower() else 0
    features['num_special_chars'] = sum(1 for c in url if c in '!@#$%^&*()=+[]{}|;:,<>?')
    features['num_encoded_chars'] = url.count('%')

    # === Domain-based features ===
    features['is_ip_address'] = 1 if is_ip_address(components['netloc'].split(':')[0]) else 0
    features['is_shortener'] = 1 if components['registered_domain'].lower() in KNOWN_SHORTENERS else 0
    features['has_suspicious_tld'] = 1 if components['suffix'].lower() in SUSPICIOUS_TLDS else 0

    # === Security features ===
    features['is_https'] = 1 if components['scheme'] == 'https' else 0
    features['has_port'] = 1 if ':' in components['netloc'].split('@')[-1] else 0

    # === Lexical features ===
    features['digit_ratio'] = features['num_digits'] / max(len(url), 1)
    features['letter_ratio'] = sum(c.isalpha() for c in url) / max(len(url), 1)
    features['special_char_ratio'] = features['num_special_chars'] / max(len(url), 1)

    # === Suspicious patterns ===
    url_lower = url.lower()
    features['num_suspicious_keywords'] = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in url_lower)
    features['has_login_keyword'] = 1 if any(kw in url_lower for kw in ['login', 'signin', 'log-in', 'sign-in']) else 0
    features['has_brand_keyword'] = 1 if any(kw in url_lower for kw in ['paypal', 'amazon', 'apple', 'microsoft', 'google', 'facebook', 'netflix']) else 0

    # === Path analysis ===
    path_segments = [s for s in components['path'].split('/') if s]
    features['num_path_segments'] = len(path_segments)
    features['max_path_segment_length'] = max((len(s) for s in path_segments), default=0)
    features['has_file_extension'] = 1 if re.search(r'\.\w{2,4}$', components['path']) else 0

    # === Entropy-like features ===
    # Character variety in domain
    domain = components['domain'].lower()
    if domain:
        unique_chars = len(set(domain))
        features['domain_char_diversity'] = unique_chars / len(domain)
    else:
        features['domain_char_diversity'] = 0

    # Vowel-consonant ratio in domain (random strings tend to have unusual ratios)
    vowels = sum(1 for c in domain if c in 'aeiou')
    consonants = sum(1 for c in domain if c.isalpha() and c not in 'aeiou')
    features['vowel_consonant_ratio'] = vowels / max(consonants, 1)

    return features


class URLFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Scikit-learn compatible transformer for extracting handcrafted URL features.

    This transformer extracts numeric features from URLs that capture
    structural patterns commonly associated with phishing attempts.

    Attributes:
        feature_names_: List of feature names (set after fit)
    """

    def __init__(self):
        self.feature_names_ = None

    def fit(self, X: pd.DataFrame, y=None):
        """Fit the transformer (no-op, stores feature names)."""
        # Extract features from first URL to get feature names
        if len(X) > 0:
            sample_url = X.iloc[0] if isinstance(X, pd.Series) else X.iloc[0, 0]
            features = compute_handcrafted_features(str(sample_url))
            self.feature_names_ = list(features.keys())
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        Transform URLs into feature matrix.

        Args:
            X: DataFrame or Series containing URLs

        Returns:
            NumPy array of shape (n_samples, n_features)
        """
        if isinstance(X, pd.DataFrame):
            urls = X.iloc[:, 0]
        else:
            urls = X

        features_list = []
        for url in urls:
            features = compute_handcrafted_features(str(url))
            features_list.append(list(features.values()))

        return np.array(features_list)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Return feature names for output."""
        return np.array(self.feature_names_ if self.feature_names_ else [])


class TextFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Simple passthrough transformer for text columns.

    This transformer extracts text from a specific column and passes it
    to downstream text vectorizers like TfidfVectorizer.
    """

    def __init__(self, column: str = 'url'):
        self.column = column

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.Series:
        """Extract the specified text column."""
        if isinstance(X, pd.DataFrame):
            return X[self.column].fillna('')
        return X.fillna('')


def extract_email_features(subject: Optional[str], body: Optional[str]) -> Dict[str, Union[int, float]]:
    """
    Extract features from optional email subject and body.

    These features complement URL features for a more comprehensive
    phishing detection when email context is available.

    Args:
        subject: Email subject line (optional)
        body: Email body text (optional)

    Returns:
        Dictionary of email-based features
    """
    features = {}

    # Subject features
    subject = subject or ''
    features['subject_length'] = len(subject)
    features['subject_num_caps'] = sum(1 for c in subject if c.isupper())
    features['subject_caps_ratio'] = features['subject_num_caps'] / max(len(subject), 1)
    features['subject_has_urgent'] = 1 if any(w in subject.lower() for w in ['urgent', 'immediate', 'action required', 'act now']) else 0
    features['subject_has_suspicious'] = 1 if any(w in subject.lower() for w in SUSPICIOUS_KEYWORDS) else 0
    features['subject_num_exclamation'] = subject.count('!')

    # Body features
    body = body or ''
    features['body_length'] = len(body)
    features['body_num_urls'] = len(re.findall(r'https?://\S+', body))
    features['body_num_caps'] = sum(1 for c in body if c.isupper())
    features['body_caps_ratio'] = features['body_num_caps'] / max(len(body), 1)
    features['body_has_urgent'] = 1 if any(w in body.lower() for w in ['urgent', 'immediate', 'action required', 'act now']) else 0
    features['body_has_suspicious'] = 1 if any(w in body.lower() for w in SUSPICIOUS_KEYWORDS) else 0
    features['body_num_exclamation'] = body.count('!')

    return features


class EmailFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Scikit-learn compatible transformer for extracting email features.

    Extracts features from email subject and body columns when available.
    """

    def __init__(self, subject_col: str = 'email_subject', body_col: str = 'email_body'):
        self.subject_col = subject_col
        self.body_col = body_col
        self.feature_names_ = None

    def fit(self, X: pd.DataFrame, y=None):
        """Fit the transformer."""
        features = extract_email_features('sample', 'sample')
        self.feature_names_ = list(features.keys())
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform email data into feature matrix."""
        features_list = []

        for idx in range(len(X)):
            subject = X[self.subject_col].iloc[idx] if self.subject_col in X.columns else None
            body = X[self.body_col].iloc[idx] if self.body_col in X.columns else None

            features = extract_email_features(subject, body)
            features_list.append(list(features.values()))

        return np.array(features_list)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Return feature names for output."""
        return np.array(self.feature_names_ if self.feature_names_ else [])


if __name__ == '__main__':
    # Demo: Extract features from sample URLs
    test_urls = [
        'https://www.google.com/search?q=test',
        'http://192.168.1.1/admin/login.php',
        'https://secure-paypal-login.tk/verify-account?id=12345',
        'http://bit.ly/suspicious-link',
        'https://www.amazon.com/dp/B08N5WRWNW'
    ]

    print("URL Feature Extraction Demo")
    print("=" * 60)

    for url in test_urls:
        print(f"\nURL: {url}")
        features = compute_handcrafted_features(url)

        # Print key features
        print(f"  Length: {features['url_length']}")
        print(f"  Is IP: {features['is_ip_address']}")
        print(f"  Is Shortener: {features['is_shortener']}")
        print(f"  Has Suspicious TLD: {features['has_suspicious_tld']}")
        print(f"  Suspicious Keywords: {features['num_suspicious_keywords']}")
        print(f"  Is HTTPS: {features['is_https']}")
