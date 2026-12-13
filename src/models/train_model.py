import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from lightgbm import LGBMRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.feature_selection import SequentialFeatureSelector
import joblib
from pathlib import Path

data = pd.read_csv('data/processed/train.csv')

x = data.drop(columns=['time_taken'])

y = data['time_taken']

trf1 = ColumnTransformer([

    ("Encode",OneHotEncoder(drop='first',sparse_output=False),[2,3,5,6,8,9,12,14]),
    
    
],remainder='passthrough')



model = LGBMRegressor()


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



pipe.fit(x,y)


Path("models").mkdir(exist_ok=True)

joblib.dump(pipe, "models/lightgbm_pipeline.pkl")
