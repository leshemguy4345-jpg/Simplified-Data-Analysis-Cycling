@echo off
py -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python -m streamlit run app.py
