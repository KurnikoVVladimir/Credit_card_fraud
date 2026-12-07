import pandas as pd
import pytest
from src.model import FraudModel
from src.utils import load_and_prepare_data

def test_model_trains():
    df = pd.DataFrame({
        "Time": range(10), "Amount": [1.0]*10, 
        "V1": [0.1]*10, "Class": [0,0,1,0,0,0,0,0,0,1]
    })
    X = df[["Amount", "V1"]]
    y = df["Class"]
    
    model = FraudModel()
    score = model.train_and_evaluate(X, y, X, y)
    assert isinstance(score, float)
    assert score >= 0.0