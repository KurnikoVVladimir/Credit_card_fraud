import lightgbm as lgb
from sklearn.metrics import average_precision_score
import numpy as np

class FraudModel:
    def __init__(self, params: dict | None = None):
        self.params = params or {}
        self.model = None

    def with_params(self, new_params: dict) -> "FraudModel":
        merged = {**self.params, **new_params}
        return FraudModel(merged)

    def train_and_evaluate(self, X_train, y_train, X_val, y_val) -> float:
        p = self.params.copy()
        p.setdefault("scale_pos_weight", 10)
        p.setdefault("verbose", -1)
        p.setdefault("n_estimators", 200)
        p.setdefault("random_state", 42)

        self.model = lgb.LGBMClassifier(**p)
        self.model.fit(X_train, y_train)
        
        proba = self.model.predict_proba(X_val)[:, 1]
        return float(average_precision_score(y_val, proba))