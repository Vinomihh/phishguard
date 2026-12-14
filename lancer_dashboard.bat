@echo off
title PhishGuard - dashboard
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" "%USERPROFILE%\anaconda3"
echo Installation des bibliotheques (une seule fois)...
python -m pip install --quiet streamlit scikit-learn xgboost seaborn matplotlib pandas
echo Lancement du dashboard : il va s ouvrir dans le navigateur.
python -m streamlit run analyst\dashboard_phishing.py
pause
