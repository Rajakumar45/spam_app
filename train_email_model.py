"""
Email Spam Detection Using LSTM - Training Script
------------------------------------------------
Trains a second LSTM model on the Enron-Spam email dataset (30,422 unique emails)
and saves:
  model/email_model.keras    -> trained model (raw text in, spam probability out)
  model/email_metrics.json   -> accuracy, precision, recall, F1, confusion matrix
  model/email_history.json   -> accuracy / loss per epoch

Run:  python train_email_model.py
(The app also runs this automatically the first time you open the Email tab.)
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
DATA_PATH = os.path.join(BASE_DIR, "data", "emails.csv.gz")
MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "email_model.keras")
METRICS_PATH = os.path.join(MODEL_DIR, "email_metrics.json")
HISTORY_PATH = os.path.join(MODEL_DIR, "email_history.json")

MAX_WORDS = 20000  # emails use a much bigger vocabulary than SMS
MAX_LEN = 200      # first 200 words of subject + body
EPOCHS = 6


def train():
    np.random.seed(42)
    tf.random.set_seed(42)
    os.makedirs(MODEL_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    df["y"] = (df["label"] == "spam").astype(int)
    print(f"Loaded {len(df)} emails ({df.y.sum()} spam, {(df.y == 0).sum()} ham)")

    X_train, X_test, y_train, y_test = train_test_split(
        np.array(df["text"].astype(str).tolist(), dtype=object), df["y"].to_numpy(),
        test_size=0.2, random_state=42, stratify=df["y"].to_numpy())

    vectorizer = layers.TextVectorization(max_tokens=MAX_WORDS, output_sequence_length=MAX_LEN)
    vectorizer.adapt(X_train)
    # Some emails contain unusual characters that end up as an empty "word" in the
    # vocabulary; such a vocabulary saves but cannot be loaded again, so remove it.
    vocab = [w for w in vectorizer.get_vocabulary()[2:] if w.strip()]
    vectorizer = layers.TextVectorization(max_tokens=MAX_WORDS, output_sequence_length=MAX_LEN,
                                          vocabulary=vocab)
    X_train_seq = vectorizer(X_train)
    X_test_seq = vectorizer(X_test)

    lstm_model = models.Sequential([
        layers.Input(shape=(MAX_LEN,)),
        layers.Embedding(input_dim=MAX_WORDS, output_dim=64, mask_zero=True),
        layers.LSTM(64),
        layers.Dropout(0.3),
        layers.Dense(1, activation="sigmoid"),
    ])
    lstm_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    lstm_model.summary()

    history = lstm_model.fit(
        X_train_seq, y_train, epochs=EPOCHS, batch_size=64, validation_split=0.1, verbose=2,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2,
                                                    restore_best_weights=True)])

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
        "spam_count": int(df.y.sum()),
        "ham_count": int((df.y == 0).sum()),
        "epochs": len(history.history["loss"]),
    }
    print(f"\nTest accuracy: {metrics['accuracy'] * 100:.2f}%")

    raw_input = layers.Input(shape=(1,), dtype=tf.string)
    full_model = models.Model(raw_input, lstm_model(vectorizer(raw_input)))
    full_model.save(MODEL_PATH)
    tf.keras.models.load_model(MODEL_PATH)  # check the saved model loads correctly

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    with open(HISTORY_PATH, "w") as f:
        json.dump({k: [float(v) for v in vals] for k, vals in history.history.items()}, f, indent=2)
    print(f"Model saved to {MODEL_PATH}")
    return metrics


if __name__ == "__main__":
    train()
