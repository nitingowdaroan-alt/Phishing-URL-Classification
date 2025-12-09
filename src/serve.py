"""
serve.py - FastAPI inference service for phishing URL classification.

This module provides a REST API for real-time phishing URL detection.

Endpoints:
- POST /predict: Classify a URL (with optional email context)
- POST /predict/batch: Classify multiple URLs
- GET /health: Health check endpoint
- GET /model/info: Model metadata

Usage:
    uvicorn src.serve:app --host 0.0.0.0 --port 8000 --reload

Example Request:
    curl -X POST http://localhost:8000/predict \
        -H "Content-Type: application/json" \
        -d '{"url": "https://suspicious-paypal-login.tk/verify"}'

Example Response:
    {
        "url": "https://suspicious-paypal-login.tk/verify",
        "is_phishing": true,
        "phishing_probability": 0.94,
        "confidence": 0.94,
        "risk_level": "high"
    }
"""

import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

# Add parent directory for imports
sys.path.insert(0, str(Path(__file__).parent.parent))


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================================
# Pydantic Models for Request/Response Schema
# ============================================================================

class URLRequest(BaseModel):
    """Request schema for single URL prediction."""
    url: str = Field(..., description="URL to classify", min_length=1)
    email_subject: Optional[str] = Field(None, description="Optional email subject")
    email_body: Optional[str] = Field(None, description="Optional email body text")

    @field_validator('url')
    @classmethod
    def validate_url(cls, v: str) -> str:
        """Basic URL validation."""
        v = v.strip()
        if not v:
            raise ValueError("URL cannot be empty")
        return v


class BatchURLRequest(BaseModel):
    """Request schema for batch URL prediction."""
    urls: List[URLRequest] = Field(..., description="List of URLs to classify", min_length=1, max_length=100)


class PredictionResponse(BaseModel):
    """Response schema for single prediction."""
    url: str = Field(..., description="The classified URL")
    is_phishing: bool = Field(..., description="Whether the URL is classified as phishing")
    phishing_probability: float = Field(..., description="Probability of being phishing (0-1)")
    confidence: float = Field(..., description="Confidence in the prediction (0-1)")
    risk_level: str = Field(..., description="Risk level: low, medium, high")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")


class BatchPredictionResponse(BaseModel):
    """Response schema for batch prediction."""
    predictions: List[PredictionResponse]
    total_count: int
    phishing_count: int
    legitimate_count: int
    processing_time_ms: float


class HealthResponse(BaseModel):
    """Response schema for health check."""
    status: str
    model_loaded: bool
    timestamp: str
    version: str


class ModelInfoResponse(BaseModel):
    """Response schema for model info."""
    model_path: str
    model_loaded: bool
    classifier_type: Optional[str]
    feature_count: Optional[int]
    load_time: Optional[str]


# ============================================================================
# Global State
# ============================================================================

class ModelState:
    """Global model state container."""

    def __init__(self):
        self.pipeline = None
        self.model_path: Optional[str] = None
        self.load_time: Optional[datetime] = None
        self.prediction_count: int = 0

    def load_model(self, model_path: str):
        """Load the trained pipeline."""
        logger.info(f"Loading model from {model_path}")
        self.pipeline = joblib.load(model_path)
        self.model_path = model_path
        self.load_time = datetime.now()
        logger.info("Model loaded successfully")

    @property
    def is_loaded(self) -> bool:
        return self.pipeline is not None


# Global model state
model_state = ModelState()


# ============================================================================
# FastAPI Application
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler - load model on startup."""
    # Startup
    model_path = os.environ.get('MODEL_PATH', 'models/phishing_url_pipeline.joblib')

    if os.path.exists(model_path):
        try:
            model_state.load_model(model_path)
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
    else:
        logger.warning(f"Model not found at {model_path}. API will return errors until model is loaded.")

    yield

    # Shutdown
    logger.info("Shutting down...")


app = FastAPI(
    title="Phishing URL Classifier API",
    description="Real-time phishing URL detection using machine learning",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# Prediction Logic
# ============================================================================

def classify_url(
    url: str,
    email_subject: Optional[str] = None,
    email_body: Optional[str] = None
) -> Dict[str, Any]:
    """
    Classify a single URL.

    Args:
        url: URL to classify
        email_subject: Optional email subject
        email_body: Optional email body

    Returns:
        Dictionary with prediction results
    """
    # Build input DataFrame
    data = {'url': [url]}
    if email_subject is not None:
        data['email_subject'] = [email_subject or '']
    if email_body is not None:
        data['email_body'] = [email_body or '']

    df = pd.DataFrame(data)

    # Get prediction
    pred = model_state.pipeline.predict(df)[0]

    # Get probability
    prob = 0.5  # Default if probability not available
    if hasattr(model_state.pipeline, 'predict_proba'):
        try:
            probs = model_state.pipeline.predict_proba(df)[0]
            prob = probs[1]  # Probability of phishing class
        except Exception:
            pass

    # Determine risk level
    if prob >= 0.8:
        risk_level = "high"
    elif prob >= 0.5:
        risk_level = "medium"
    else:
        risk_level = "low"

    return {
        'is_phishing': bool(pred),
        'phishing_probability': float(prob),
        'confidence': float(max(prob, 1 - prob)),
        'risk_level': risk_level
    }


# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/", include_in_schema=False)
async def root():
    """Root endpoint redirect to docs."""
    return {"message": "Phishing URL Classifier API", "docs": "/docs"}


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint for monitoring."""
    return HealthResponse(
        status="healthy" if model_state.is_loaded else "degraded",
        model_loaded=model_state.is_loaded,
        timestamp=datetime.now().isoformat(),
        version="1.0.0"
    )


@app.get("/model/info", response_model=ModelInfoResponse)
async def model_info():
    """Get information about the loaded model."""
    classifier_type = None
    feature_count = None

    if model_state.is_loaded:
        try:
            clf = model_state.pipeline.named_steps.get('classifier')
            classifier_type = type(clf).__name__
        except Exception:
            pass

    return ModelInfoResponse(
        model_path=model_state.model_path or "Not loaded",
        model_loaded=model_state.is_loaded,
        classifier_type=classifier_type,
        feature_count=feature_count,
        load_time=model_state.load_time.isoformat() if model_state.load_time else None
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: URLRequest):
    """
    Classify a single URL as phishing or legitimate.

    Args:
        request: URLRequest containing the URL and optional email context

    Returns:
        PredictionResponse with classification result

    Example Request:
        {
            "url": "https://secure-bank-login.tk/verify",
            "email_subject": "Urgent: Verify your account",
            "email_body": "Click the link to verify..."
        }

    Example Response:
        {
            "url": "https://secure-bank-login.tk/verify",
            "is_phishing": true,
            "phishing_probability": 0.92,
            "confidence": 0.92,
            "risk_level": "high",
            "processing_time_ms": 15.3
        }
    """
    if not model_state.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please check server logs."
        )

    start_time = time.time()

    try:
        result = classify_url(
            url=request.url,
            email_subject=request.email_subject,
            email_body=request.email_body
        )

        processing_time = (time.time() - start_time) * 1000  # Convert to ms

        model_state.prediction_count += 1

        # Log prediction for monitoring
        logger.info(
            f"Prediction: url={request.url[:50]}... "
            f"is_phishing={result['is_phishing']} "
            f"prob={result['phishing_probability']:.3f}"
        )

        return PredictionResponse(
            url=request.url,
            is_phishing=result['is_phishing'],
            phishing_probability=result['phishing_probability'],
            confidence=result['confidence'],
            risk_level=result['risk_level'],
            processing_time_ms=round(processing_time, 2)
        )

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchURLRequest):
    """
    Classify multiple URLs in a single request.

    Args:
        request: BatchURLRequest containing list of URLs

    Returns:
        BatchPredictionResponse with all classification results

    Note:
        Maximum 100 URLs per batch request.
    """
    if not model_state.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please check server logs."
        )

    start_time = time.time()
    predictions = []
    phishing_count = 0

    try:
        for url_request in request.urls:
            result = classify_url(
                url=url_request.url,
                email_subject=url_request.email_subject,
                email_body=url_request.email_body
            )

            if result['is_phishing']:
                phishing_count += 1

            predictions.append(PredictionResponse(
                url=url_request.url,
                is_phishing=result['is_phishing'],
                phishing_probability=result['phishing_probability'],
                confidence=result['confidence'],
                risk_level=result['risk_level'],
                processing_time_ms=0  # Will be set at batch level
            ))

        processing_time = (time.time() - start_time) * 1000
        model_state.prediction_count += len(predictions)

        logger.info(
            f"Batch prediction: {len(predictions)} URLs, "
            f"{phishing_count} phishing detected"
        )

        return BatchPredictionResponse(
            predictions=predictions,
            total_count=len(predictions),
            phishing_count=phishing_count,
            legitimate_count=len(predictions) - phishing_count,
            processing_time_ms=round(processing_time, 2)
        )

    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


@app.post("/reload")
async def reload_model(model_path: Optional[str] = None):
    """
    Reload the model from disk.

    Args:
        model_path: Optional new model path. Uses default if not provided.

    Returns:
        Status message
    """
    path = model_path or os.environ.get('MODEL_PATH', 'models/phishing_url_pipeline.joblib')

    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"Model file not found: {path}")

    try:
        model_state.load_model(path)
        return {"status": "success", "message": f"Model reloaded from {path}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to reload model: {str(e)}")


# ============================================================================
# Middleware for Request Logging
# ============================================================================

@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log all incoming requests."""
    start_time = time.time()

    response = await call_next(request)

    process_time = (time.time() - start_time) * 1000
    logger.debug(
        f"{request.method} {request.url.path} "
        f"- {response.status_code} "
        f"- {process_time:.2f}ms"
    )

    return response


# ============================================================================
# CLI Entry Point
# ============================================================================

if __name__ == '__main__':
    import uvicorn

    port = int(os.environ.get('PORT', 8000))
    host = os.environ.get('HOST', '0.0.0.0')

    uvicorn.run(
        "serve:app",
        host=host,
        port=port,
        reload=True,
        log_level="info"
    )
