# Spam & Email Detector

Classify any SMS or email as **Spam** or **Safe** with a TensorFlow LSTM model — try it in the browser, or run it locally to scan your own inbox.

**Live demo: [raja-spam-detector.streamlit.app](https://raja-spam-detector.streamlit.app)** · *(free Streamlit host — may take ~20s to wake)*

![Check a message](screenshots/app_check_message.png)

## What it does

- **Check a message** — paste any text, get SPAM / SAFE with a confidence score
- **Check many (CSV)** — upload a CSV of messages, classify all of them, download the results
- **Check my email** — read-only scan of your Gmail / Yahoo / Zoho inbox (local run only), combining the model with sender verification (DMARC/DKIM) so real promos, OTPs and order updates aren't flagged as spam
- **Model dashboard** — accuracy / loss curves, confusion matrix, precision / recall / F1

## Models

Two LSTM classifiers built with TensorFlow / Keras:

| Model | Trained on | Test accuracy |
| --- | --- | --- |
| SMS | SMS Spam Collection (5,572 messages) | ~98% |
| Email | Enron-Spam (30,422 emails, 1999–2005) | ~98.7% |

Architecture: `TextVectorization (5k vocab, 50 tokens) → Embedding (32, masked) → LSTM (64) → Dropout (0.3) → Dense (sigmoid)`. Adam optimizer, binary cross-entropy, early stopping on validation loss, 80/20 split.

**Stack:** Python · TensorFlow / Keras · Streamlit · scikit-learn · IMAP

## Run locally

Needs Python 3.11.

```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py                              # opens http://localhost:8501
```

The model trains itself on first run (~1 min). On Windows you can instead double-click `run_app.bat`.

<details>
<summary><b>Scan your own inbox (Check My Email tab)</b></summary>

1. Turn on **2-Step Verification** in your Google account, then create an **App Password** at
   https://myaccount.google.com/apppasswords (name it "Spam Detector").
2. Open the **📧 Check My Email** tab, enter your Gmail address and the 16-letter App Password, click **Check emails**.
3. Optionally turn on **🔔 Keep checking every minute** and leave the page open — new emails pop up in the app (and as a desktop notification on Mac).

- Emails are opened **read-only**: nothing is moved, deleted or marked as read.
- No internet? Choose **Sample emails (offline demo)** for 8 built-in examples.
- If Gmail says IMAP is disabled: Gmail → Settings → *Forwarding and POP/IMAP* → enable IMAP.
- To avoid retyping, create `.streamlit/secrets.toml` (git-ignored, never uploaded):
  ```toml
  EMAIL_ADDRESS = "yourname@gmail.com"
  EMAIL_APP_PASSWORD = "abcd efgh ijkl mnop"
  ```

**How a verdict is decided**

| Result | Meaning |
|---|---|
| 🚫 SPAM | Model says spam **and** the sender is not verified |
| ⚠️ CHECK | Spam-like text, but the sender is verified (DMARC/DKIM) — usually a real promo or notification |
| ✅ SAFE | Model says normal, or you clicked *Trust this sender* |

</details>

<details>
<summary><b>Project structure & troubleshooting</b></summary>

```
spam_app/
├── app.py               # Streamlit interface
├── train_model.py       # Trains the SMS LSTM, saves model + metrics
├── train_email_model.py # Trains the email LSTM
├── email_checker.py     # IMAP reader, sender verification, decisions
├── email_tab.py         # "Check My Email" tab
├── data/                # SMS + Enron datasets, sample emails
├── model/               # Saved model (created on first run)
└── run_app.bat / .sh    # One-click launchers
```

| Problem | Fix |
|---|---|
| "Python is not installed" | Install Python 3.11, tick **Add to PATH**, restart |
| TensorFlow fails to install | Use Python 3.11 (not newer/older) |
| Browser doesn't open | Open http://localhost:8501 manually |
| Install broke midway | Delete the `venv` folder and run again |

To retrain, run `python train_model.py` or delete the `model/` folder.

</details>

## Limitations

The SMS dataset is from 2012 and mostly UK-based, so modern India-specific scams (fake KYC / UPI / bank-block texts) can slip through. The email dataset is old (1999–2005), which is why sender verification backs up the model on modern automated mail. Training on a newer, India-specific dataset is the planned next step.

---

Built by Raja Kumar in Bangalore
