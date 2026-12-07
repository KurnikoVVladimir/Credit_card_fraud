import itertools
import yaml
import pandas as pd
import numpy as np
from src.model import FraudModel

def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def load_and_prepare_data(config: dict):
    df = pd.read_csv(config["data"]["path"])
    df["Class"] = df["Class"].astype(str).str.replace("'", "").astype(int)
    df = df.sort_values("Time").reset_index(drop=True)

    df["hour"] = (df["Time"] // 3600) % 24
    df["is_night"] = df["hour"].isin([0, 1, 2, 3, 4, 5]).astype(int)
    df["amount_lag_1"] = df["Amount"].shift(1)
    df["amount_roll_mean"] = df["Amount"].shift(1).rolling(10).mean()
    df = df.fillna(0)

    split_idx = int(len(df) * (1 - config["data"]["val_fraction"]))
    train, val = df.iloc[:split_idx], df.iloc[split_idx:]

    features = [c for c in df.columns if c not in ["Class", "Time"]]
    return (
        train[features], train["Class"],
        val[features], val["Class"]
    )

def decode_vector(vector: np.ndarray, space: dict) -> dict:
    params = {}
    for idx, (name, spec) in enumerate(space.items()):
        val = float(np.clip(vector[idx], spec["min"], spec["max"]))
        params[name] = int(round(val)) if spec["type"] == "int" else val
    return params

def run_de(X_train, y_train, X_val, y_val, space: dict, de_cfg: dict, base_model: FraudModel):
    from src.de_core import DifferentialEvolution
    bounds = [(s["min"], s["max"]) for s in space.values()]
    
    def objective(vec):
        params = decode_vector(vec, space)
        score = base_model.with_params(params).train_and_evaluate(X_train, y_train, X_val, y_val)
        return -score

    de = DifferentialEvolution(bounds, **de_cfg)
    best_vec, best_score, history = de.fit(objective)
    
    return {
        "method": "Дифференциальная эволюция (DE)",
        "params": decode_vector(best_vec, space),
        "score": -best_score,
        "history": [-h for h in history]
    }

def run_grid(X_train, y_train, X_val, y_val, grid_cfg: dict, base_model: FraudModel):
    names = list(grid_cfg.keys())
    history, best_score, best_params = [], -1.0, {}

    for combo in itertools.product(*[grid_cfg[n] for n in names]):
        params = dict(zip(names, combo))
        score = base_model.with_params(params).train_and_evaluate(X_train, y_train, X_val, y_val)
        if score > best_score:
            best_score, best_params = score, params
        history.append(best_score)

    return {"method": "Поиск по сетке (Grid)", "params": best_params, "score": best_score, "history": history}

def run_random(X_train, y_train, X_val, y_val, space: dict, cfg: dict, base_model: FraudModel):
    rng = np.random.default_rng(cfg["seed"])
    low = np.array([s["min"] for s in space.values()])
    high = np.array([s["max"] for s in space.values()])
    history, best_score, best_params = [], -1.0, {}

    for _ in range(cfg["n_iter"]):
        vec = rng.uniform(low, high)
        params = decode_vector(vec, space)
        score = base_model.with_params(params).train_and_evaluate(X_train, y_train, X_val, y_val)
        if score > best_score:
            best_score, best_params = score, params
        history.append(best_score)

    return {"method": "Случайный поиск (Random)", "params": best_params, "score": best_score, "history": history}