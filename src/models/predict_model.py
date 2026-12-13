import pandas as pd
import joblib
import numpy as np
import mlflow

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Swiggy Delivery Time Prediction")



test = pd.read_csv(PROJECT_ROOT / "data/processed/test.csv")

X_test = test.drop(columns=["time_taken"])
y_test = test["time_taken"]


model = joblib.load(PROJECT_ROOT / "models/lightgbm_pipeline.pkl")


predictions = model.predict(X_test)


mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)


results = pd.DataFrame({
    "Actual": y_test,
    "Predicted": predictions
})

output_path = PROJECT_ROOT / "reports"
output_path.mkdir(parents=True, exist_ok=True)

prediction_path = output_path / "predictions.csv"
results.to_csv(prediction_path, index=False)


with mlflow.start_run(run_name="LightGBM_Test_Evaluation"):

    mlflow.log_metrics({
        "test_MAE": mae,
        "test_RMSE": rmse,
        "test_R2": r2
    })

    mlflow.log_artifact(str(prediction_path), artifact_path="evaluation")


print("Test Evaluation Results")
print("-----------------------")
print(f"MAE:  {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2:   {r2:.4f}")