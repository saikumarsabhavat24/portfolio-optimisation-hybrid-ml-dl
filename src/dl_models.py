"""A small network for sequences of daily observations."""
import os

from sklearn.preprocessing import StandardScaler

# Leave some CPU capacity for the dashboard.
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")


def scale_windows(scaler, x):
    # StandardScaler needs a table. Restore the sequence shape afterwards.
    table = x.reshape(-1, x.shape[2])
    return scaler.transform(table).reshape(x.shape)


def train_lstm(x, y, epochs=5):
    # Import only when training so data exploration starts quickly.
    import tensorflow as tf

    tf.keras.utils.set_random_seed(42)
    scaler = StandardScaler()
    scaler.fit(x.reshape(-1, x.shape[2]))
    scaled = scale_windows(scaler, x)
    model = tf.keras.Sequential([
        tf.keras.Input(shape=x.shape[1:]),
        tf.keras.layers.LSTM(16),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy")
    model.fit(scaled, y, epochs=epochs, batch_size=64, shuffle=False, verbose=0)
    return model, scaler


def predict_lstm(model, scaler, x):
    scaled = scale_windows(scaler, x)
    return model.predict(scaled, batch_size=128, verbose=0).ravel()
