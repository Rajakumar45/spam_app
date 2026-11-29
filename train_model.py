"""
Spam Message Detection Using LSTM - Training Script
---------------------------------------------------
Trains the LSTM model on the SMS Spam Collection dataset and saves:
  model/spam_model.keras   -> the trained model (includes the text vectorizer)
  model/metrics.json       -> accuracy, precision, recall, F1, confusion matrix
  model/history.json       -> accuracy / loss for every epoch (for graphs)

Run:  python train_model.py
(The app also runs this automatically the first time if no model is found.)
"""
import json
import os

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "spam.tsv")
MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "spam_model.keras")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")
HISTORY_PATH = os.path.join(MODEL_DIR, "history.json")

MAX_WORDS = 5000   # vocabulary size: keep the 5000 most common words
MAX_LEN = 50       # every message is padded/cut to 50 words
EPOCHS = 10        # maximum; training stops early when it stops improving


def load_data():
    df = pd.read_csv(DATA_PATH, sep="\t", header=None, names=["label", "message"])
    df["label_num"] = df["label"].map({"ham": 0, "spam": 1})
    return df


def train():
    np.random.seed(42)
    tf.random.set_seed(42)
    os.makedirs(MODEL_DIR, exist_ok=True)

    # 1. Load data
    df = load_data()
    print(f"Loaded {len(df)} messages ({(df.label == 'spam').sum()} spam, {(df.label == 'ham').sum()} ham)")

    # 2. Split 80% train / 20% test
    X_train, X_test, y_train, y_test = train_test_split(
        np.array(df["message"].tolist(), dtype=object), df["label_num"].to_numpy(),
        test_size=0.2, random_state=42, stratify=df["label_num"].to_numpy())

    # 3. Text -> numbers
    vectorizer = layers.TextVectorization(max_tokens=MAX_WORDS, output_sequence_length=MAX_LEN)
    vectorizer.adapt(X_train)
    X_train_seq = vectorizer(X_train)
    X_test_seq = vectorizer(X_test)

    # 4. LSTM model
    lstm_model = models.Sequential([
        layers.Input(shape=(MAX_LEN,)),
        layers.Embedding(input_dim=MAX_WORDS, output_dim=32, mask_zero=True),  # ignore padding
        layers.LSTM(64),
        layers.Dropout(0.3),
        layers.Dense(1, activation="sigmoid"),
    ])
    lstm_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    lstm_model.summary()

    # 5. Train
    history = lstm_model.fit(X_train_seq, y_train, epochs=EPOCHS, batch_size=32,
                             validation_split=0.1, verbose=2,
                             callbacks=[tf.keras.callbacks.EarlyStopping(
                                 monitor="val_loss", patience=2, restore_best_weights=True)])

    # 6. Evaluate on unseen test data
    y_prob = lstm_model.predict(X_test_seq, verbose=0).ravel()
    y_pred = (y_prob > 0.5).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "total": int(len(df)),
        "spam_count": int((df.label == "spam").sum()),
        "ham_count": int((df.label == "ham").sum()),
        "epochs": len(history.history["loss"]),
    }
    print(f"\nTest accuracy: {metrics['accuracy'] * 100:.2f}%")

    # 7. Save one end-to-end model: raw text in -> spam probability out
    raw_input = layers.Input(shape=(1,), dtype=tf.string)
    full_model = models.Model(raw_input, lstm_model(vectorizer(raw_input)))
    full_model.save(MODEL_PATH)

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    with open(HISTORY_PATH, "w") as f:
        json.dump({k: [float(v) for v in vals] for k, vals in history.history.items()}, f, indent=2)

    print(f"Model saved to {MODEL_PATH}")
    return metrics


if __name__ == "__main__":
    train()
