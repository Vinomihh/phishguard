# -*- coding: utf-8 -*-
"""
PhishGuard - relance tout le projet en une commande :
    python run_pipeline.py
"""

import os
import subprocess
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
ETAPES = [
    ("1/7 Ingestion du jeu UCI", "engineer/ingestion.py"),
    ("2/7 Pipeline de données (Spark)", "engineer/pipeline_spark.py"),
    ("3/7 Analyse descriptive (Spark SQL)", "analyst/analyse_spark.py"),
    ("4/7 Analyse descriptive et graphiques (pandas)", "analyst/analyse_phishing.py"),
    ("5/7 Modélisation (Spark MLlib)", "scientist/modelisation_spark.py"),
    ("6/7 Modélisation (scikit-learn + XGBoost)", "scientist/modelisation.py"),
    ("7/7 Inférence par lots", "engineer/inference_batch.py"),
]

# graphiques enregistrés sans fenêtre ; Spark utilise le même Python que ce script
env = dict(os.environ, MPLBACKEND="Agg", PYSPARK_PYTHON=sys.executable,
           PYSPARK_DRIVER_PYTHON=sys.executable)
for titre, script in ETAPES:
    print(f"\n=== {titre} ===")
    r = subprocess.run([sys.executable, os.path.join(ICI, script)], cwd=ICI, env=env)
    if r.returncode != 0:
        if "Spark" in titre:
            print("Étape Spark en échec (Java 17 installé ? JAVA_HOME défini ?) : on continue.")
            continue
        sys.exit(f"Échec à l'étape : {titre}")

print("\nTerminé. Pour lancer le dashboard :")
print("    streamlit run analyst/dashboard_phishing.py")
