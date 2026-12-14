@echo off
title PhishGuard - pipeline complet
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" "%USERPROFILE%\anaconda3"
if not defined JAVA_HOME for /d %%J in ("%USERPROFILE%\.jdks\temurin-17*") do set "JAVA_HOME=%%~fJ"
if defined JAVA_HOME (set "PATH=%JAVA_HOME%\bin;%PATH%" & echo Java : %JAVA_HOME%) else (echo Java introuvable : les etapes Spark seront sautees.)
echo Installation des bibliotheques...
python -m pip install --quiet -r requirements.txt
python run_pipeline.py
pause
