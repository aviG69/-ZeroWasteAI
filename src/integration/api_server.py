"""
API Server for Zero Waste Initiative AI
Class 11 AI Project - CBSE 417

FastAPI server providing REST endpoints for AI model inference
to be consumed by the web application.

Author: Class 11 AI Project Team
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import uvicorn

# Try to import ML libraries
try:
    import numpy as np
    import pandas as pd
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    import tensorflow as tf
    from tensorflow import keras
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

# Import our AI modules
import sys
sys.path.append(str(Path(__file__).parent.parent))

try:
    from ai_models.waste_classifier import predict_single_image, CLASS_NAMES, CLASS_DESCRIPTIONS
    from ai_models.trend_predictor import WasteTrendPredictor
    from ai_models.recommendation_engine import WasteRecommendationEngine
    from ai_models.anomaly_detector import WasteAnomalyDetector, Anomaly
    MODELS_AVAILABLE = True
except ImportError:
    MODELS_AVAILABLE = False
    print("Warning: AI models not available for import")


# Pydantic models for request/response
class WasteClassificationRequest(BaseModel):
    image_base64: str = Field(..., description="Base64 encoded image")


class WasteClassificationResponse(BaseModel):
    predictions: List[Dict]
    timestamp: str


class TrendPredictionRequest(BaseModel):
    school_mobile: str
    horizon_days: int = 7
    method: str = "lstm"


class TrendPredictionResponse(BaseModel):
    predictions: Dict[str, List[Dict]]
    horizon_days: int
    method: str
    generated_at: str


class RecommendationRequest(BaseModel):
    class_stats: Dict
    school_stats: Dict
    all_classes: List[Dict]


class RecommendationResponse(BaseModel):
    recommendations: List[Dict]
    generated_at: str


class AnomalyDetectionRequest(BaseModel):
    entries: List[Dict]


class AnomalyDetectionResponse(BaseModel):
    anomalies: List[Dict]
    summary: Dict
    generated_at: str


class HealthResponse(BaseModel):
    status: str
    models_loaded: Dict[str, bool]
    timestamp: str


# Global model instances
models = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup."""
    global models
    
    print("Loading AI models...")
    
    # Initialize model instances (lazy loading)
    models['trend_predictor'] = WasteTrendPredictor() if MODELS_AVAILABLE else None
    models['recommendation_engine'] = WasteRecommendationEngine() if MODELS_AVAILABLE else None
    models['anomaly_detector'] = WasteAnomalyDetector() if MODELS_AVAILABLE else None
    models['waste_classifier_path'] = 'assets/model_weights/waste_classifier.keras'
    
    # Try to load pre-trained models
    model_dir = Path('assets/model_weights')
    
    # Load trend predictor if exists
    if models['trend_predictor'] and model_dir.exists():
        try:
            # Models would be loaded here in production
            print("Trend predictor initialized")
        except Exception as e:
            print(f"Could not load trend predictor: {e}")
    
    # Load anomaly detector if exists
    if models['anomaly_detector'] and model_dir.exists():
        try:
            print("Anomaly detector initialized")
        except Exception as e:
            print(f"Could not load anomaly detector: {e}")
    
    print("AI models loaded")
    yield
    
    # Cleanup on shutdown
    print("Shutting down...")


app = FastAPI(
    title="Zero Waste Initiative AI API",
    description="REST API for AI-powered waste management insights",
    version="1.0.0",
    lifespan=lifespan
)

# CORS for web app integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        models_loaded={
            'waste_classifier': TF_AVAILABLE and Path(models.get('waste_classifier_path', '')).exists(),
            'trend_predictor': models.get('trend_predictor') is not None,
            'recommendation_engine': models.get('recommendation_engine') is not None,
            'anomaly_detector': models.get('anomaly_detector') is not None,
        },
        timestamp=datetime.now().isoformat()
    )


@app.post("/api/v1/classify-waste", response_model=WasteClassificationResponse)
async def classify_waste(file: UploadFile = File(...)):
    """
    Classify waste type from uploaded image.
    
    Args:
        file: Image file (JPG, PNG)
        
    Returns:
        Top 3 predictions with confidence scores
    """
    
    if not TF_AVAILABLE:
        raise HTTPException(status_code=503, detail="TensorFlow not available")
    
    model_path = models.get('waste_classifier_path')
    if not model_path or not Path(model_path).exists():
        raise HTTPException(status_code=503, detail="Waste classifier model not found")
    
    try:
        # Save uploaded file temporarily
        import tempfile
        import base64
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name
        
        # Predict
        predictions = predict_single_image(model_path, tmp_path, top_k=3)
        
        # Clean up
        os.unlink(tmp_path)
        
        return WasteClassificationResponse(
            predictions=predictions,
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Classification failed: {str(e)}")


@app.post("/api/v1/classify-waste-base64", response_model=WasteClassificationResponse)
async def classify_waste_base64(request: WasteClassificationRequest):
    """
    Classify waste from base64 encoded image.
    
    Args:
        request: Base64 encoded image
        
    Returns:
        Top 3 predictions with confidence scores
    """
    
    if not TF_AVAILABLE:
        raise HTTPException(status_code=503, detail="TensorFlow not available")
    
    model_path = models.get('waste_classifier_path')
    if not model_path or not Path(model_path).exists():
        raise HTTPException(status_code=503, detail="Waste classifier model not found")
    
    try:
        import base64
        import tempfile
        
        # Decode base64
        image_data = base64.b64decode(request.image_base64)
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp:
            tmp.write(image_data)
            tmp_path = tmp.name
        
        # Predict
        predictions = predict_single_image(model_path, tmp_path, top_k=3)
        
        # Clean up
        os.unlink(tmp_path)
        
        return WasteClassificationResponse(
            predictions=predictions,
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Classification failed: {str(e)}")


@app.post("/api/v1/predict-trends", response_model=TrendPredictionResponse)
async def predict_trends(request: TrendPredictionRequest):
    """
    Predict waste generation trends.
    
    Args:
        request: School mobile, horizon, and method
        
    Returns:
        Predictions for each waste type
    """
    
    if not models.get('trend_predictor'):
        raise HTTPException(status_code=503, detail="Trend predictor not available")
    
    try:
        # In production, fetch data from Firebase
        # For now, generate synthetic data
        from ai_models.trend_predictor import generate_synthetic_data
        
        df = generate_synthetic_data(days=180)
        
        predictor = models['trend_predictor']
        
        # Train if not already trained
        if not predictor.is_trained:
            if request.method == 'lstm' and TF_AVAILABLE:
                predictor.train_lstm(df, epochs=20)
            elif request.method == 'prophet':
                predictor.train_prophet(df)
        
        # Generate predictions
        predictions = predictor.predict(df, request.horizon_days, request.method)
        
        # Format response
        start_date = datetime.now().date() + timedelta(days=1)
        dates = [(start_date + timedelta(days=i)).isoformat() for i in range(request.horizon_days)]
        
        formatted = {}
        for waste_type, values in predictions.items():
            formatted[waste_type] = [
                {'date': dates[i], 'predicted_kg': round(float(values[i]), 2)}
                for i in range(min(len(values), len(dates)))
            ]
        
        return TrendPredictionResponse(
            predictions=formatted,
            horizon_days=request.horizon_days,
            method=request.method,
            generated_at=datetime.now().isoformat()
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/api/v1/recommendations", response_model=RecommendationResponse)
async def get_recommendations(request: RecommendationRequest):
    """
    Get AI-powered recommendations for a class.
    
    Args:
        request: Class stats, school stats, all classes
        
    Returns:
        Prioritized recommendations
    """
    
    if not models.get('recommendation_engine'):
        raise HTTPException(status_code=503, detail="Recommendation engine not available")
    
    try:
        engine = models['recommendation_engine']
        
        recs = engine.generate_recommendations(
            request.class_stats,
            request.school_stats,
            request.all_classes,
            max_recommendations=6
        )
        
        return RecommendationResponse(
            recommendations=[r.to_dict() for r in recs],
            generated_at=datetime.now().isoformat()
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Recommendation failed: {str(e)}")


@app.post("/api/v1/detect-anomalies", response_model=AnomalyDetectionResponse)
async def detect_anomalies(request: AnomalyDetectionRequest):
    """
    Detect anomalies in waste entries.
    
    Args:
        request: List of waste entries
        
    Returns:
        Detected anomalies with severity
    """
    
    if not models.get('anomaly_detector'):
        raise HTTPException(status_code=503, detail="Anomaly detector not available")
    
    try:
        detector = models['anomaly_detector']
        
        # Train on provided data if not trained
        if not detector.is_trained and len(request.entries) > 20:
            detector.train(request.entries)
        
        # Detect anomalies
        anomalies = detector.detect(request.entries)
        summary = detector.get_anomaly_summary(anomalies)
        
        return AnomalyDetectionResponse(
            anomalies=[a.to_dict() for a in anomalies],
            summary=summary,
            generated_at=datetime.now().isoformat()
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Anomaly detection failed: {str(e)}")


@app.get("/api/v1/model-info")
async def model_info():
    """Get information about available models."""
    
    return {
        "models": {
            "waste_classifier": {
                "type": "CNN (MobileNetV2 transfer learning)",
                "classes": CLASS_NAMES if 'CLASS_NAMES' in globals() else [],
                "input_size": "224x224 RGB",
                "framework": "TensorFlow/Keras",
                "available": TF_AVAILABLE and Path(models.get('waste_classifier_path', '')).exists()
            },
            "trend_predictor": {
                "type": "LSTM + Prophet",
                "horizons": [7, 30],
                "waste_types": ["plastic", "organic", "metal", "plastic_recycled"],
                "framework": "TensorFlow/Keras + Prophet",
                "available": models.get('trend_predictor') is not None
            },
            "recommendation_engine": {
                "type": "Rule-based + Collaborative filtering",
                "recommendation_types": [
                    "activity_suggestion", "reward_optimization",
                    "badge_strategy", "waste_reduction", "peer_comparison"
                ],
                "framework": "scikit-learn + custom logic",
                "available": models.get('recommendation_engine') is not None
            },
            "anomaly_detector": {
                "type": "Isolation Forest + LOF + Statistical",
                "anomaly_types": [
                    "spike", "drop", "pattern_break", "duplicate",
                    "inconsistent", "out_of_hours", "unusual_combo"
                ],
                "framework": "scikit-learn + scipy",
                "available": models.get('anomaly_detector') is not None
            }
        },
        "version": "1.0.0",
        "timestamp": datetime.now().isoformat()
    }


@app.get("/api/v1/classes")
async def get_waste_classes():
    """Get waste classification classes."""
    
    return {
        "classes": CLASS_NAMES if 'CLASS_NAMES' in globals() else [],
        "descriptions": CLASS_DESCRIPTIONS if 'CLASS_DESCRIPTIONS' in globals() else {}
    }


# Error handlers
@app.exception_handler(404)
async def not_found_handler(request, exc):
    return JSONResponse(
        status_code=404,
        content={"error": "Endpoint not found", "path": str(request.url)}
    )


@app.exception_handler(500)
async def internal_error_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": str(exc)}
    )


def main():
    parser = argparse.ArgumentParser(description='AI API Server')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Host')
    parser.add_argument('--port', type=int, default=8000, help='Port')
    parser.add_argument('--reload', action='store_true', help='Auto-reload')
    
    args = parser.parse_args()
    
    uvicorn.run(
        "api_server:app",
        host=args.host,
        port=args.port,
        reload=args.reload
    )


if __name__ == '__main__':
    main()