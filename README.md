# Spam Message Detection Using LSTM

A deep learning web app that classifies SMS / text messages as **Spam** or **Safe (Ham)** using an LSTM neural network.
It runs completely on your own computer and opens in your browser.

## Screenshots
![Check a message](screenshots/app_check_message.png)
![Model performance](screenshots/app_performance.png)
![Check many messages](screenshots/app_batch_csv.png)
![Check my email](screenshots/app_email.png)

## Features
- **Check a Message:** type or paste any message and get SPAM / SAFE with a confidence score
- **Check My Email:** reads your latest Gmail / Yahoo / Zoho emails (read-only) and marks each one SPAM, CHECK or SAFE; can keep checking every minute and notify you about new emails
- **Check Many (CSV):** upload a CSV of messages, classify all of them, and download the results
- **Model Performance:** accuracy and loss graphs, confusion matrix, precision / recall / F1

## Requirements
- Windows 10/11 (or Mac / Linux)
- **Python 3.10, 3.11 or 3.12** (3.11 recommended): https://www.python.org/downloads/
  When installing on Windows, **tick "Add python.exe to PATH"**
- An internet connection, only for the first-time library install

## How to run (Windows, easiest)
1. Unzip the folder (right-click → Extract All). Don't run it from inside the zip.
2. Double-click **`run_app.bat`**
3. The first time, it installs the libraries (3–5 minutes) and trains the model (about 1 minute).
4. The app opens in your browser at **http://localhost:8501**
5. To stop the app, close the black command window.

After the first time, it starts in a few seconds.

## How to run (manual / Mac / Linux)
```
python -m venv venv
venv\Scripts\activate          (Windows)
source venv/bin/activate       (Mac/Linux)
pip install -r requirements.txt
python train_model.py          (optional; the app does this automatically)
streamlit run app.py
```
On Mac/Linux you can also run `./run_app.sh`.

## How to run (Mac)
1. Install **Python 3.11** from https://www.python.org/downloads/macos/
2. Open **Terminal** and go to the project folder:
   ```
   cd ~/Downloads/spam_app
   ```
3. Run:
   ```
   chmod +x run_app.sh
   ./run_app.sh
   ```
4. The app opens at http://localhost:8501. Press **Ctrl + C** in Terminal to stop it.

## Project structure
```
spam_app/
├── app.py                 # Web interface (Streamlit)
├── train_model.py         # Loads data, trains the LSTM, saves the model and metrics
├── data/spam.tsv          # SMS Spam Collection dataset (5,572 messages)
├── data/emails.csv.gz     # Enron-Spam email dataset (30,422 emails, compressed)
├── data/sample_emails/    # 8 example emails for the offline demo
├── train_email_model.py   # Trains the email LSTM model
├── email_checker.py       # Reads emails over IMAP, sender verification, decisions
├── email_tab.py           # "Check My Email" tab of the app
├── model/                 # Trained model is saved here (created on first run)
├── sample_messages.csv    # Example file for the "Check Many" tab
├── requirements.txt       # Python libraries
├── run_app.bat            # One-click launcher (Windows)
└── run_app.sh             # Launcher (Mac / Linux)
```

## Email checking (Check My Email tab)
1. Turn on **2-Step Verification** in your Google account, then create an **App Password** at
   https://myaccount.google.com/apppasswords (name it "Spam Detector").
2. Open the **📧 Check My Email** tab, enter your Gmail address and the 16-letter App Password, click **Check emails**.
3. Turn on **🔔 Keep checking for new emails every minute** and leave the page open. New emails pop up in the
   app and, on a Mac, as a desktop notification.

- The first time you open this tab, the email model is trained (3–5 minutes, one time only).
- Emails are opened **read-only**: nothing is moved, deleted or marked as read.
- No internet? Choose **Sample emails (offline demo)** to see 8 built-in example emails.
- If Gmail says IMAP is disabled: Gmail → Settings → *Forwarding and POP/IMAP* → enable IMAP.
- Optional: to avoid typing the details every time, create `.streamlit/secrets.toml` with
  ```
  EMAIL_ADDRESS = "yourname@gmail.com"
  EMAIL_APP_PASSWORD = "abcd efgh ijkl mnop"
  ```
  This file stores the password in plain text on your computer. It is listed in `.gitignore`, so it is never uploaded to GitHub.

**How the result is decided**
| Result | Meaning |
|---|---|
| 🚫 SPAM | The LSTM model says spam **and** the sender is not verified |
| ⚠️ CHECK | Spam-like text, but the sender is verified (DMARC/DKIM), e.g. really from amazon.in – usually a promotion or notification |
| ✅ SAFE | The model says normal, or you clicked *Trust this sender* |

The email model is a second LSTM trained on the **Enron-Spam** dataset (30,422 unique emails, 1999–2005),
test accuracy ≈ 98.7%. Because those emails are old, modern automated emails (OTPs, order updates, social
notifications) often look spam-like to the model; sender verification and trusted senders handle this.

## Model
Text Vectorization (5,000 words, 50 tokens) → Embedding (32, padding masked) → LSTM (64) → Dropout (0.3) → Dense (sigmoid)
- Optimizer: Adam · Loss: Binary cross-entropy · Early stopping on validation loss
- 80/20 train/test split · Test accuracy ≈ 98%

To retrain the model, run `python train_model.py`, or delete the files in the `model` folder.

## Troubleshooting
| Problem | Fix |
|---|---|
| "Python is not installed" | Install Python 3.11, tick **Add to PATH**, then restart the PC |
| TensorFlow fails to install | Your Python version is too new or too old. Use Python 3.11 |
| Browser doesn't open | Open http://localhost:8501 manually |
| Install interrupted / broken | Delete the `venv` folder and double-click `run_app.bat` again |

## Limitation
The dataset is from 2012 and mostly UK-based, so modern scams (fake KYC / UPI / bank-block messages)
may sometimes be missed. Training on a newer, India-specific dataset would fix this (future scope).
