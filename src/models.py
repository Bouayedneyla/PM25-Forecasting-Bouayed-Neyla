"""BiLSTM regressor (G17): training with early stopping on an inner split, then refit."""
import os, time
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
from preprocessing import Preprocessor
import keras

BATCH, MAX_EPOCHS, PATIENCE = 256, 60, 7

def build(cfg, n_features):
    
    from keras import layers
    inp = keras.Input((cfg["window_size"], n_features))
    x = inp
    for i in range(cfg["num_layers"]):
        x = layers.Bidirectional(layers.LSTM(cfg["hidden_size"],
                                             return_sequences=i < cfg["num_layers"] - 1))(x)
        x = layers.Dropout(cfg["dropout"])(x)
    model = keras.Model(inp, layers.Dense(1)(x))
    model.compile(optimizer=keras.optimizers.Adam(cfg["learning_rate"], clipnorm=1.0), loss="mse")
    return model

def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))

def predict(model, pre, X):
    return pre.y_inverse(model.predict(pre.transform(X), batch_size=2048, verbose=0).ravel())

def inner_search(cfg, X, y, tr, va, seed=42, max_epochs=MAX_EPOCHS):
    """Train on tr, early-stop on va (both inside the outer training fold)."""
    import keras
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    pre = Preprocessor(cfg["window_size"], cfg.get("use_pm", True)).fit(X[tr], y[tr])
    Ztr, Zva = pre.transform(X[tr]), pre.transform(X[va])
    model = build(cfg, Ztr.shape[2])
    stop = keras.callbacks.EarlyStopping(patience=PATIENCE, restore_best_weights=True)
    h = model.fit(Ztr, pre.y_transform(y[tr]), validation_data=(Zva, pre.y_transform(y[va])),
                  epochs=max_epochs, batch_size=BATCH, callbacks=[stop], verbose=0)
    best_epoch = int(np.argmin(h.history["val_loss"])) + 1
    return rmse(y[va], predict(model, pre, X[va])), best_epoch, h.history

def refit(cfg, X, y, tr, epochs, seed=42):
    """Refit on the whole outer training fold for the epoch count found above."""
    import keras
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    pre = Preprocessor(cfg["window_size"], cfg.get("use_pm", True)).fit(X[tr], y[tr])
    Ztr = pre.transform(X[tr])
    model = build(cfg, Ztr.shape[2])
    t = time.time()
    model.fit(Ztr, pre.y_transform(y[tr]), epochs=epochs, batch_size=BATCH, verbose=0)
    return model, pre, time.time() - t
