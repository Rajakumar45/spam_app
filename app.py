"""
Spam Message Detection Using LSTM - Web App
-------------------------------------------
Run:  streamlit run app.py
The app opens in your browser at http://localhost:8501
"""
import json
import os

import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "spam_model.keras")
METRICS_PATH = os.path.join(BASE_DIR, "model", "metrics.json")
HISTORY_PATH = os.path.join(BASE_DIR, "model", "history.json")
EMAIL_MODEL_PATH = os.path.join(BASE_DIR, "model", "email_model.keras")
EMAIL_METRICS_PATH = os.path.join(BASE_DIR, "model", "email_metrics.json")

st.set_page_config(page_title="Spam Detector | LSTM", page_icon="🛡️", layout="wide")

# ---------- Styling ----------
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1150px;}
.hero {background: linear-gradient(120deg, #1e3a8a 0%, #4338ca 55%, #7c3aed 100%);
       padding: 28px 32px; border-radius: 16px; color: white; margin-bottom: 22px;}
.hero h1 {margin: 0; font-size: 2.1rem; color: white;}
.hero p {margin: 6px 0 0; opacity: .9; font-size: 1.02rem;}
.result {padding: 22px 26px; border-radius: 14px; margin-top: 8px;}
.result.spam {background: #fef2f2; border: 2px solid #ef4444;}
.result.ham  {background: #f0fdf4; border: 2px solid #22c55e;}
.result h2 {margin: 0 0 4px; font-size: 1.7rem;}
.result.spam h2 {color: #b91c1c;}
.result.ham h2  {color: #15803d;}
.result p {margin: 0; color: #374151;}
.bar {height: 12px; background: #e5e7eb; border-radius: 6px; overflow: hidden; margin: 12px 0 4px;}
.bar > div {height: 100%; border-radius: 6px;}
.footer {text-align:center; color:#6b7280; font-size:.85rem; margin-top: 30px;}
</style>
""", unsafe_allow_html=True)


# ---------- Load (or train) the model ----------
@st.cache_resource(show_spinner=False)
def load_model():
    import tensorflow as tf
    if not os.path.exists(MODEL_PATH):
        from train_model import train
        train()
    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_resource(show_spinner=False)
def load_email_model():
    import tensorflow as tf
    if not os.path.exists(EMAIL_MODEL_PATH):
        from train_email_model import train as train_email
        train_email()
    return tf.keras.models.load_model(EMAIL_MODEL_PATH)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def predict(model, texts):
    import tensorflow as tf
    arr = tf.constant([[t] for t in texts])
    return model.predict(arr, verbose=0).ravel()


if not os.path.exists(MODEL_PATH):
    with st.spinner("First run: training the LSTM model (about 1 minute)..."):
        model = load_model()
else:
    with st.spinner("Loading model..."):
        model = load_model()

metrics = load_json(METRICS_PATH)
history = load_json(HISTORY_PATH)

# ---------- Header ----------
st.markdown("""
<div class="hero">
  <h1>🛡️ Spam Message Detector</h1>
  <p>Deep learning (LSTM) model that reads an SMS / text message and tells you if it is <b>Spam</b> or <b>Safe</b>.</p>
</div>
""", unsafe_allow_html=True)

# ---------- Sidebar ----------
with st.sidebar:
    st.header("📊 Model Summary")
    st.metric("Test Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
    c1, c2 = st.columns(2)
    c1.metric("Precision", f"{metrics['precision'] * 100:.1f}%")
    c2.metric("Recall", f"{metrics['recall'] * 100:.1f}%")
    st.metric("F1-score", f"{metrics['f1'] * 100:.1f}%")
    st.divider()
    st.markdown(f"**Dataset:** SMS Spam Collection (UCI)")
    st.markdown(f"**Messages:** {metrics['total']:,} ({metrics['spam_count']} spam, {metrics['ham_count']:,} ham)")
    st.markdown(f"**Train / Test:** {metrics['train_size']:,} / {metrics['test_size']:,}")
    st.markdown(f"**Epochs trained:** {metrics['epochs']}")
    st.markdown("**Architecture:** Text Vectorization → Embedding (32) → LSTM (64) → Dropout (0.3) → Dense (sigmoid)")

    st.divider()
    st.caption("7th Semester Assignment · Raja Kumar · B.E. CSE (AI & ML)")

tab1, tab_mail, tab2, tab3 = st.tabs(["🔍 Check a Message", "📧 Check My Email", "📁 Check Many (CSV)",
                                      "📈 Model Performance"])

# ---------- Tab 1: single message ----------
SAMPLES = {
    "🎁 Prize scam": "Congratulations! You have won a FREE iPhone 15. Click the link to claim your prize now!",
    "💰 Cash offer": "URGENT! Your number has been selected for a cash reward of Rs 10,000. Call 09061701461 now",
    "👋 Friend": "Hey, are we still meeting for lunch tomorrow at 1?",
    "📚 Class notes": "Please send me the notes from today's class, I missed the lecture",
}

with tab1:
    if "msg" not in st.session_state:
        st.session_state.msg = ""

    st.write("**Try a sample message:**")
    cols = st.columns(len(SAMPLES))
    for col, (label, text) in zip(cols, SAMPLES.items()):
        if col.button(label, width="stretch"):
            st.session_state.msg = text

    message = st.text_area("Or type / paste your own message:", key="msg", height=120,
                           placeholder="e.g. You have won a free holiday! Text WIN to 80086")

    if st.button("Check Message", type="primary", width="stretch"):
        if not message.strip():
            st.warning("Please type a message first.")
        else:
            prob = float(predict(model, [message])[0])
            is_spam = prob > 0.5
            conf = prob if is_spam else 1 - prob
            color = "#ef4444" if is_spam else "#22c55e"
            title = "🚫 SPAM" if is_spam else "✅ SAFE (Not Spam)"
            note = ("This looks like a spam / scam message. Do not click links or share personal details."
                    if is_spam else "This looks like a normal, genuine message.")
            st.markdown(f"""
<div class="result {'spam' if is_spam else 'ham'}">
  <h2>{title}</h2>
  <p>{note}</p>
  <div class="bar"><div style="width:{conf * 100:.1f}%; background:{color};"></div></div>
  <p><b>Confidence: {conf * 100:.1f}%</b> &nbsp;·&nbsp; Spam probability: {prob * 100:.1f}%</p>
</div>""", unsafe_allow_html=True)

# ---------- Email tab ----------
with tab_mail:
    from email_tab import render_email_tab
    render_email_tab(load_email_model, predict, EMAIL_MODEL_PATH, EMAIL_METRICS_PATH)

# ---------- Tab 2: batch CSV ----------
with tab2:
    st.write("Upload a **CSV file** with a column named `message`. The app will classify every row.")
    uploaded = st.file_uploader("Choose CSV file", type=["csv"])
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"Could not read the file: {e}")
            df = None
        if df is not None:
            if "message" not in df.columns:
                st.error("The CSV must have a column named 'message'.")
            else:
                texts = df["message"].fillna("").astype(str).tolist()
                probs = predict(model, texts)
                df["prediction"] = np.where(probs > 0.5, "SPAM", "HAM")
                df["spam_probability_%"] = (probs * 100).round(1)
                n_spam = int((df["prediction"] == "SPAM").sum())
                c1, c2, c3 = st.columns(3)
                c1.metric("Total messages", len(df))
                c2.metric("Spam", n_spam)
                c3.metric("Safe", len(df) - n_spam)
                st.dataframe(df, width="stretch", hide_index=True)
                st.download_button("⬇️ Download results", df.to_csv(index=False).encode(),
                                   "spam_results.csv", "text/csv")

# ---------- Tab 3: performance ----------
with tab3:
    import matplotlib.pyplot as plt

    c1, c2 = st.columns(2)
    epochs = range(1, len(history["accuracy"]) + 1)

    with c1:
        st.subheader("Accuracy per Epoch")
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.plot(epochs, history["accuracy"], marker="o", label="Training", color="#4338ca")
        ax.plot(epochs, history["val_accuracy"], marker="o", label="Validation", color="#f59e0b")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy"); ax.grid(alpha=.3); ax.legend()
        st.pyplot(fig)

        st.subheader("Loss per Epoch")
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.plot(epochs, history["loss"], marker="o", label="Training", color="#4338ca")
        ax.plot(epochs, history["val_loss"], marker="o", label="Validation", color="#f59e0b")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.grid(alpha=.3); ax.legend()
        st.pyplot(fig)

    with c2:
        st.subheader("Confusion Matrix")
        cm = np.array(metrics["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(4.6, 3.8))
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=16,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["Ham", "Spam"]); ax.set_yticks([0, 1], ["Ham", "Spam"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        st.pyplot(fig)

        st.subheader("How to read this")
        tn, fp, fn, tp = cm.ravel()
        st.markdown(f"""
- **{tn}** normal messages correctly marked safe
- **{tp}** spam messages correctly caught
- **{fp}** normal messages wrongly marked spam
- **{fn}** spam messages that were missed
""")

st.markdown('<div class="footer">Spam Message Detection Using LSTM · Built with TensorFlow & Streamlit</div>',
            unsafe_allow_html=True)
