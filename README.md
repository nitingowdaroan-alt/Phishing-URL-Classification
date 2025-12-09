# Phishing URL Classification System

An end-to-end machine learning system for detecting phishing URLs. The system analyzes URL structure, lexical patterns, and optionally email context to classify URLs as phishing (1) or legitimate (0) with probability scores.

## Problem Statement

Phishing attacks remain one of the most prevalent cybersecurity threats. This system provides automated detection of phishing URLs using:

- **Structural analysis**: URL length, path depth, query parameters
- **Domain analysis**: Suspicious TLDs, IP addresses, URL shorteners
- **Lexical patterns**: Character n-grams via TF-IDF
- **Suspicious indicators**: Brand impersonation, urgency keywords

**Binary Classification:**
- `0` = Legitimate URL
- `1` = Phishing URL

## Project Structure

```
phishing-url-detector/
├── data/                    # Dataset storage
│   └── sample_urls.csv      # Sample training data
├── notebooks/               # Jupyter notebooks for exploration
├── src/                     # Source code
│   ├── __init__.py          # Package initialization
│   ├── features.py          # Feature extraction module
│   ├── train.py             # Model training pipeline
│   ├── evaluate.py          # Evaluation and interpretability
│   └── serve.py             # FastAPI inference service
├── models/                  # Trained model storage
├── requirements.txt         # Python dependencies
├── Dockerfile               # Container configuration
└── README.md                # This file
```

### Module Responsibilities

| Module | Description |
|--------|-------------|
| `features.py` | URL parsing, handcrafted feature extraction, sklearn transformers |
| `train.py` | Data loading, preprocessing, pipeline construction, hyperparameter tuning |
| `evaluate.py` | Metrics computation, confusion matrix, feature importance analysis |
| `serve.py` | FastAPI REST API for real-time predictions |

## Installation

### Requirements

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### Dependencies

**Core:**
- pandas, numpy, scikit-learn, scipy
- tldextract (URL parsing)
- joblib (model persistence)

**API:**
- FastAPI, uvicorn, pydantic

**Optional:**
- imbalanced-learn (oversampling)
- mlflow (experiment tracking)
- nltk/spacy (advanced NLP)
- beautifulsoup4 (HTML parsing)

## Quick Start

### 1. Train a Model

```bash
# Basic training
python src/train.py --data data/sample_urls.csv --output models/

# With hyperparameter tuning
python src/train.py --data data/sample_urls.csv --output models/ --tune --search random --n-iter 20

# Include email features (if available in data)
python src/train.py --data data/urls_with_email.csv --output models/ --include-email
```

### 2. Evaluate the Model

```bash
python src/evaluate.py --model models/phishing_url_pipeline.joblib --data models/test_data.csv

# Test single URL
python src/evaluate.py --model models/phishing_url_pipeline.joblib --data models/test_data.csv \
    --test-url "http://suspicious-paypal-login.tk/verify"
```

### 3. Start the API Server

```bash
# Development
uvicorn src.serve:app --reload --host 0.0.0.0 --port 8000

# Production
MODEL_PATH=models/phishing_url_pipeline.joblib uvicorn src.serve:app --host 0.0.0.0 --port 8000 --workers 4
```

### 4. Make Predictions

```bash
# Single prediction
curl -X POST http://localhost:8000/predict \
    -H "Content-Type: application/json" \
    -d '{"url": "http://secure-paypal-login.tk/verify-account"}'

# Response:
{
    "url": "http://secure-paypal-login.tk/verify-account",
    "is_phishing": true,
    "phishing_probability": 0.94,
    "confidence": 0.94,
    "risk_level": "high",
    "processing_time_ms": 15.3
}

# Batch prediction
curl -X POST http://localhost:8000/predict/batch \
    -H "Content-Type: application/json" \
    -d '{"urls": [{"url": "https://google.com"}, {"url": "http://phishing.tk/login"}]}'
```

## Feature Engineering

### Handcrafted Features (35+ features)

**Length-based:**
- `url_length`, `domain_length`, `path_length`, `query_length`

**Count-based:**
- `num_dots`, `num_hyphens`, `num_digits`, `num_subdomains`
- `num_special_chars`, `num_path_segments`

**Binary indicators:**
- `has_at_symbol`, `has_double_slash`, `is_ip_address`
- `is_shortener`, `is_https`, `has_suspicious_tld`
- `has_login_keyword`, `has_brand_keyword`

**Ratios:**
- `digit_ratio`, `letter_ratio`, `special_char_ratio`
- `domain_char_diversity`, `vowel_consonant_ratio`

### TF-IDF Features

**URL Character N-grams:**
```python
TfidfVectorizer(
    analyzer='char_wb',
    ngram_range=(3, 5),
    max_features=5000,
    min_df=2,
    sublinear_tf=True
)
```

Captures patterns like:
- `.tk/`, `.xyz/` (suspicious TLDs)
- `login`, `verify`, `secure` (phishing keywords)
- `paypa`, `amazo` (brand misspellings)

## Model Pipeline

```
┌─────────────────────────────────────────────────────────────┐
│                    ColumnTransformer                         │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────────────┐   ┌─────────────────────────────┐  │
│  │  URL Numeric        │   │  URL TF-IDF                 │  │
│  │  ┌───────────────┐  │   │  ┌─────────────────────┐    │  │
│  │  │URLFeatureExtr │  │   │  │TfidfVectorizer      │    │  │
│  │  │  (35 features)│  │   │  │  (char n-grams)     │    │  │
│  │  └───────────────┘  │   │  │  (5000 features)    │    │  │
│  │  ┌───────────────┐  │   │  └─────────────────────┘    │  │
│  │  │SimpleImputer  │  │   └─────────────────────────────┘  │
│  │  └───────────────┘  │                                    │
│  │  ┌───────────────┐  │                                    │
│  │  │StandardScaler │  │                                    │
│  │  └───────────────┘  │                                    │
│  └─────────────────────┘                                    │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│              LogisticRegression                             │
│              (class_weight='balanced')                      │
└─────────────────────────────────────────────────────────────┘
```

## Hyperparameter Tuning

```python
param_grid = {
    'features__url_tfidf__ngram_range': [(2, 4), (3, 5), (3, 6)],
    'features__url_tfidf__min_df': [1, 2, 5],
    'features__url_tfidf__max_features': [3000, 5000, 8000],
    'classifier__C': [0.01, 0.1, 1.0, 10.0]
}

# Optimizes F1 score for phishing class
search = RandomizedSearchCV(
    pipeline, param_grid,
    scoring='f1',
    cv=StratifiedKFold(5),
    n_iter=20
)
```

## Handling Class Imbalance

1. **Class Weights:** `class_weight='balanced'` in LogisticRegression
2. **Oversampling:** Integration with imbalanced-learn's `RandomOverSampler`
3. **Stratified Splitting:** Maintains class proportions in train/test

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/predict` | POST | Classify single URL |
| `/predict/batch` | POST | Classify multiple URLs (max 100) |
| `/health` | GET | Health check |
| `/model/info` | GET | Model metadata |
| `/reload` | POST | Reload model from disk |

### Request Schema

```json
{
    "url": "https://example.com/path",
    "email_subject": "Optional subject",
    "email_body": "Optional body text"
}
```

### Response Schema

```json
{
    "url": "https://example.com/path",
    "is_phishing": false,
    "phishing_probability": 0.12,
    "confidence": 0.88,
    "risk_level": "low",
    "processing_time_ms": 8.5
}
```

## Docker Deployment

### Build and Run

```bash
# Build image
docker build -t phishing-classifier .

# Run container
docker run -d -p 8000:8000 \
    -v $(pwd)/models:/app/models \
    -e MODEL_PATH=/app/models/phishing_url_pipeline.joblib \
    phishing-classifier
```

### Dockerfile

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY models/ ./models/

ENV MODEL_PATH=/app/models/phishing_url_pipeline.joblib
EXPOSE 8000

CMD ["uvicorn", "src.serve:app", "--host", "0.0.0.0", "--port", "8000"]
```

## Production Considerations

### Monitoring & Logging

```python
# Predictions are logged with:
logger.info(f"Prediction: url={url[:50]}... is_phishing={result} prob={prob:.3f}")
```

### Data Drift Detection

Monitor these distributions over time:
- URL length distribution
- Domain diversity
- Suspicious TLD frequency
- Prediction probability distribution

### MLflow Integration

```python
import mlflow

with mlflow.start_run():
    mlflow.log_params(best_params)
    mlflow.log_metrics(metrics)
    mlflow.sklearn.log_model(pipeline, "model")
```

## Model Interpretability

For linear models (LogisticRegression), inspect top features:

```python
# Top phishing indicators (positive coefficients)
ngram:logi    +2.3456  # "login" pattern
ngram:.tk/    +2.1234  # suspicious TLD
numeric:is_ip +1.8901  # IP address instead of domain

# Top legitimate indicators (negative coefficients)
ngram:.com    -1.5678  # common TLD
ngram:www.    -1.4567  # standard subdomain
numeric:is_https -1.2345  # HTTPS protocol
```

## Data Sources

The system is designed to work with datasets containing:
- **url**: The URL string (required)
- **label**: 0 (legitimate) or 1 (phishing) (required)
- **email_subject**: Email subject line (optional)
- **email_body**: Email body text (optional)

Public datasets:
- [PhishTank](https://www.phishtank.com/)
- [OpenPhish](https://openphish.com/)
- [Kaggle Phishing URLs](https://www.kaggle.com/datasets)

## License

MIT License

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request
