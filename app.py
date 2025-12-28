from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd
from typing import List
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load model
try:
    model = joblib.load("best_model.joblib")
    logger.info("Model loaded successfully")
except Exception as e:
    logger.error(f"Error loading model: {e}")
    raise

# Initialize FastAPI application
app = FastAPI(
    title="Wine Classification API",
    description="API for wine classification based on chemical properties",
    version="1.0.0"
)

# Define input data schema
class WineFeatures(BaseModel):
    alcohol: float
    malic_acid: float
    ash: float
    alcalinity_of_ash: float
    magnesium: float
    total_phenols: float
    flavanoids: float
    nonflavanoid_phenols: float
    proanthocyanins: float
    color_intensity: float
    hue: float
    od280_od315_of_diluted_wines: float
    proline: float
    
    class Config:
        schema_extra = {
            "example": {
                "alcohol": 13.5,
                "malic_acid": 2.5,
                "ash": 2.6,
                "alcalinity_of_ash": 20.0,
                "magnesium": 100.0,
                "total_phenols": 2.8,
                "flavanoids": 3.0,
                "nonflavanoid_phenols": 0.3,
                "proanthocyanins": 2.0,
                "color_intensity": 5.5,
                "hue": 1.04,
                "od280_od315_of_diluted_wines": 3.5,
                "proline": 1050.0
            }
        }

class PredictionResponse(BaseModel):
    prediction: int
    class_name: str
    probabilities: List[float]
    features: dict

# Health check endpoint
@app.get("/")
async def root():
    return {
        "message": "Wine Classification API",
        "status": "active",
        "model_type": "RandomForestClassifier"
    }

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

# Model information endpoint
@app.get("/model-info")
async def model_info():
    return {
        "model_type": "RandomForestClassifier",
        "n_estimators": 100,
        "features": [
            "alcohol", "malic_acid", "ash", "alcalinity_of_ash",
            "magnesium", "total_phenols", "flavanoids", "nonflavanoid_phenols",
            "proanthocyanins", "color_intensity", "hue",
            "od280_od315_of_diluted_wines", "proline"
        ],
        "classes": ["class_0", "class_1", "class_2"]
    }

# Prediction endpoint
@app.post("/predict", response_model=PredictionResponse)
async def predict(features: WineFeatures):
    try:
        # Convert input data
        input_dict = features.dict()
        input_df = pd.DataFrame([input_dict])
        
        # Make prediction
        prediction = model.predict(input_df)[0]
        probabilities = model.predict_proba(input_df)[0].tolist()
        
        # Class names
        class_names = ["class_0", "class_1", "class_2"]
        class_name = class_names[prediction] if prediction < len(class_names) else f"class_{prediction}"
        
        logger.info(f"Prediction made: class {prediction}")
        
        return PredictionResponse(
            prediction=int(prediction),
            class_name=class_name,
            probabilities=probabilities,
            features=input_dict
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
