#!/bin/bash
# Mac / Linux launcher
cd "$(dirname "$0")"
if [ ! -d venv ]; then
  echo "Creating virtual environment (first time only)..."
  python3 -m venv venv
fi
source venv/bin/activate
if [ ! -f venv/installed.txt ]; then
  echo "Installing libraries (first time only, 3-5 minutes)..."
  pip install --upgrade pip && pip install -r requirements.txt && echo done > venv/installed.txt
fi
streamlit run app.py
