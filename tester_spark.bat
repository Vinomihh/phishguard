@echo off
title PhishGuard - test Spark
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" "%USERPROFILE%\anaconda3"
if not defined JAVA_HOME for /d %%J in ("%USERPROFILE%\.jdks\temurin-17*") do set "JAVA_HOME=%%~fJ"
if defined JAVA_HOME (set "PATH=%JAVA_HOME%\bin;%PATH%" & echo Java : %JAVA_HOME%) else (echo Java introuvable.)
for /f "delims=" %%P in ('where python') do (set "PYSPARK_PYTHON=%%P" & goto :ok)
:ok
set "PYSPARK_DRIVER_PYTHON=%PYSPARK_PYTHON%"
echo Installation de PySpark (une seule fois, quelques minutes)...
python -m pip install --quiet pyspark pyarrow
echo === Pipeline Spark ===
python engineer\pipeline_spark.py
echo === Analyse Spark SQL ===
python analyst\analyse_spark.py
echo TEST SPARK TERMINE
pause
