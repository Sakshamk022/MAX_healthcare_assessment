import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score

def evaluate_npz(model_path, npz_path):
    model = tf.keras.models.load_model(model_path)
    data = np.load(npz_path)

    if "x_val" in data and "y_val" in data:
        x = data["x_val"]
        y = data["y_val"].reshape(-1)
    elif "x_test" in data and "y_test" in data:
        x = data["x_test"]
        y = data["y_test"].reshape(-1)
    else:
        raise ValueError("Unsupported dataset format")

    x = x.astype("float32") / 255.0
    preds = model.predict(x, verbose=0)
    preds = np.argmax(preds, axis=1)

    return accuracy_score(y, preds)

if __name__ == "__main__":
    print("Inference module ready")
