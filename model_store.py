import os
import pickle

from river import linear_model, optim, preprocessing

from .config import MODEL_DIR

os.makedirs(MODEL_DIR, exist_ok=True)


def create_model():
    return preprocessing.StandardScaler() | linear_model.LogisticRegression(
        optimizer=optim.SGD(0.05),
        l2=0.0001,
    )


def model_path(symbol: str) -> str:
    return os.path.join(MODEL_DIR, f"model_{symbol}.pkl")


def load_model(symbol: str):
    path = model_path(symbol)
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return create_model()


def save_model(symbol: str, model):
    with open(model_path(symbol), "wb") as f:
        pickle.dump(model, f)
