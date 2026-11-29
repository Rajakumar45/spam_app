# Spam Message Detection Using LSTM

A deep learning web app that classifies SMS / text messages as **Spam** or **Safe (Ham)** using an LSTM neural network.
It runs completely on your own computer and opens in your browser.

## Screenshots
![Check a message](screenshots/app_check_message.png)
![Model performance](screenshots/app_performance.png)
![Check many messages](screenshots/app_batch_csv.png)

## Features
- **Check a Message:** type or paste any message and get SPAM / SAFE with a confidence score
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
├── model/                 # Trained model is saved here (created on first run)
├── sample_messages.csv    # Example file for the "Check Many" tab
├── requirements.txt       # Python libraries
├── run_app.bat            # One-click launcher (Windows)
└── run_app.sh             # Launcher (Mac / Linux)
```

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
