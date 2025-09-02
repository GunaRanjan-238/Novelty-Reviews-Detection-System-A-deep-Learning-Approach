
import os, random, numpy as np, tensorflow as tf

def set_seed(seed: int = 42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def reshape_for_sequence(X: np.ndarray, time_steps: int = 32) -> np.ndarray:
    n, d = X.shape
    rem = d % time_steps
    if rem != 0:
        pad = time_steps - rem
        X = np.pad(X, ((0,0),(0,pad)), mode='constant')
        d = X.shape[1]
    feat = d // time_steps
    return X.reshape(n, time_steps, feat)
