# Swiggy Delivery Time Prediction

An end-to-end Machine Learning and MLOps project that predicts food delivery time using delivery partner information, order details, traffic conditions, weather, and delivery distance.

The project combines machine learning, experiment tracking, data versioning, API development, and an interactive web application into one workflow.

---

## Project Overview

Accurately estimating food delivery time can help improve delivery planning and customer experience.

This project uses a **LightGBM Regressor** to estimate delivery time based on multiple factors affecting food delivery operations.

The trained model is deployed through a FastAPI backend and an interactive Streamlit frontend.

## Key Features

- Exploratory Data Analysis and data preprocessing.
- Feature encoding using OneHotEncoder.
- Sequential Backward Feature Selection.
- Delivery time prediction using LightGBM.
- Experiment tracking using MLflow.
- Data and pipeline versioning using DVC.
- Model evaluation using MAE, RMSE, and R².
- REST API development using FastAPI.
- Interactive dashboard and prediction interface using Streamlit.
- Data visualizations using Plotly.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn, LightGBM |
| Experiment Tracking | MLflow |
| Data Versioning | DVC |
| Backend | FastAPI |
| Frontend | Streamlit |
| Model Serialization | Joblib |
| Version Control | Git, GitHub |



## Application Screenshots

### 1. Dashboard
Overview of delivery statistics, average delivery time, distance distribution and traffic conditions.

![Dashboard](images/Dashboard.png)

### 2. Delivery Time Prediction
Interactive interface for entering delivery details and generating predictions using the trained LightGBM model.

![Prediction](images/Prediction.png)

### 3. Data Insights
Visual analysis of delivery time across different traffic, weather and vehicle conditions.

![Data Insights](images/Data-insights.png)


## Project Architecture

```mermaid
flowchart TD
    A[Raw Dataset] --> B[Data Cleaning]
    B --> C[Processed Dataset]
    C --> D[Model Training]
    D --> E[LightGBM Pipeline]
    E --> F[Model Evaluation]
    F --> G[Saved Model]
    G --> H[FastAPI Backend]
    H --> I[Streamlit Frontend]
    I --> J[Delivery Time Prediction]

    D -.-> K[MLflow Experiment Tracking]
    B -.-> L[DVC Pipeline]
    D -.-> L
    F -.-> L
```

## Machine Learning Workflow

### 1. Data Understanding and EDA

- Examined dataset structure and feature distributions.
- Performed univariate and bivariate analysis.
- Studied relationships between delivery time and different features.
- Identified patterns affecting delivery time.

### 2. Data Preprocessing

- Handled missing values.
- Prepared numerical and categorical features.
- Applied categorical encoding.
- Built preprocessing pipelines using Scikit-learn.

### 3. Model Development

The final model uses:

- **Algorithm:** LightGBM Regressor
- **Encoding:** OneHotEncoder
- **Feature Selection:** Sequential Backward Feature Selection
- **Task:** Regression

### 4. Model Evaluation

The model is evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

### 5. MLOps Implementation

**DVC**
- Automates the data cleaning, model training, and model evaluation stages.
- Tracks pipeline dependencies and outputs.
- Supports reproducibility through pipeline versioning.

**MLflow**
- Tracks model experiments.
- Logs model parameters and evaluation metrics.
- Stores trained model artifacts.

### 6. Deployment

The application uses two components:

- **FastAPI:** Handles prediction requests and serves the trained model.
- **Streamlit:** Provides an interactive user interface for entering delivery details and viewing predictions.

## Project Structure

```text
swiggy-delivery-time-prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── lightgbm_pipeline.pkl
│
├── notebooks/
│   ├── 1_understanding_data.ipynb
│   ├── 2_eda_on_data.ipynb
│   ├── 3_baseline_model.ipynb
│   ├── 4_model_experimentation.ipynb
│   └── 5_Final_Model.ipynb
│
├── reports/
│
├── src/
│   ├── data/
│   │   └── data_cleaning.py
│   │
│   └── models/
│       ├── train_model.py
│       └── predict_model.py
│
├── api.py
├── app.py
├── dvc.yaml
├── dvc.lock
├── params.yaml
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/CallMeeAman/swiggy-delivery-time-prediction.git

cd swiggy-delivery-time-prediction
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**

```powershell
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the DVC Pipeline

```bash
dvc repro
```

This executes the configured data cleaning, model training, and model evaluation stages.

### 5. Start the FastAPI Backend

Open the first terminal:

```bash
uvicorn api:app --host 127.0.0.1 --port 8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### 6. Start the Streamlit Application

Open another terminal:

```bash
streamlit run app.py
```

The application will open in your browser.

## Future Improvements

- Deploy the application to a cloud platform.
- Implement automated model retraining.
- Monitor model performance over time.
- Improve prediction reliability with additional data.
- Introduce automated model version management.

---

## Author

**Aman Sharma**

BCA Graduate | Pursuing MCA in Data Science

Interested in Data Science, Machine Learning, and MLOps.

[GitHub Profile](https://github.com/CallMeeAman)