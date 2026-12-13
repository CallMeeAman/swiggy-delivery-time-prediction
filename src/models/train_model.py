import numpy as np
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from lightgbm import LGBMRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Swiggy Delivery Time Prediction")


data = pd.read_csv(PROJECT_ROOT / "data/processed/train.csv")

x = data.drop(columns=["time_taken"])
y = data["time_taken"]


# Encoding
trf1 = ColumnTransformer([
    ("Encode", OneHotEncoder(drop="first", sparse_output=False),
     [2, 3, 5, 6, 8, 9, 12, 14])
], remainder="passthrough")


# Model
model = LGBMRegressor(random_state=42)


pipe = Pipeline([
    ("Encoder", trf1),

    ("Feature_Selection", SequentialFeatureSelector(
        estimator=model,
        n_features_to_select="auto",
        direction="backward",
        scoring="neg_root_mean_squared_error",
        cv=3,
        n_jobs=-1
    )),

    ("Model", model)
])


with mlflow.start_run(run_name="LightGBM_Feature_Selection"):

    pipe.fit(x, y)

    predictions = pipe.predict(x)

    
    mae = mean_absolute_error(y, predictions)
    rmse = np.sqrt(mean_squared_error(y, predictions))
    r2 = r2_score(y, predictions)

    
    mlflow.log_params({
        "model": "LightGBM",
        "feature_selection": "Sequential Backward Selection",
        "n_features_to_select": "auto",
        "cv": 3,
        "scoring": "neg_root_mean_squared_error",
        "encoding": "OneHotEncoder"
    })

    mlflow.log_params({
        f"model_{key}": value
        for key, value in model.get_params().items()
        if value is not None
    })

    
    mlflow.log_metrics({
        "train_MAE": mae,
        "train_RMSE": rmse,
        "train_R2": r2
    })

    
    model_path = PROJECT_ROOT / "models" / "lightgbm_pipeline.pkl"
    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipe, model_path)

    
    mlflow.sklearn.log_model(
    pipe,
    artifact_path="model",
    serialization_format="cloudpickle"
)

    print("Model training completed!")
    print(f"Training MAE: {mae:.2f}")
    print(f"Training RMSE: {rmse:.2f}")
    print(f"Training R2: {r2:.4f}")