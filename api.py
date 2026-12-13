import joblib
import pandas as pd

from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent


model = joblib.load(
    PROJECT_ROOT / "models" / "lightgbm_pipeline.pkl"
)

app = FastAPI(
    title="Swiggy Delivery Time Prediction API",
    description="API for predicting food delivery time using a trained LightGBM model.",
    version="1.0.0"
)


class DeliveryInput(BaseModel):
    age: float
    ratings: float
    weather: str
    traffic: str
    vehicle_condition: int
    type_of_order: str
    type_of_vehicle: str
    multiple_deliveries: float
    festival: str
    city_type: str
    is_weekend: int
    pickup_time_minutes: float
    order_time_of_day: str
    distance: float
    distance_type: str


@app.post("/predict")
def predict_delivery_time(data: DeliveryInput):

    input_data = pd.DataFrame([data.model_dump()])

    prediction = model.predict(input_data)[0]

    return {
        "predicted_delivery_time": round(float(prediction), 2),
        "unit": "minutes"
    }


@app.get("/")
def home():
    return {
        "message": "Swiggy Delivery Time Prediction API is running!"
    }