import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import os
from pathlib import Path

data = pd.read_csv('data/raw/Swiggy_Data.csv')

data = data.dropna()

train,test = train_test_split(data,test_size=0.2,random_state=42)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

output_path = PROJECT_ROOT / "data" / "processed"
output_path.mkdir(parents=True, exist_ok=True)

train.to_csv(output_path / "train.csv", index=False)
test.to_csv(output_path / "test.csv", index=False)