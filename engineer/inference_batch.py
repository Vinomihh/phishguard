# -*- coding: utf-8 -*-
"""
PhishGuard - Inférence par lots

Prend un CSV de nouveaux sites (mêmes 30 colonnes que le dataset UCI, sans "Result")
et écrit un CSV avec la prédiction et la probabilité de phishing.

Usage :
    python inference_batch.py chemin/entree.csv chemin/sortie.csv
Sans argument : prédit sur data/exemple_nouveaux_sites.csv -> data/predictions.csv
"""

import os
import sys
import joblib
import pandas as pd

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.abspath(os.path.join(ICI, ".."))
MODELE = os.path.join(RACINE, "scientist", "modele_final.pkl")


def predire(entree, sortie):
    modele = joblib.load(MODELE)
    df = pd.read_csv(entree)
    colonnes = list(modele.feature_names_in_)
    manquantes = [c for c in colonnes if c not in df.columns]
    if manquantes:
        raise SystemExit(f"Colonnes manquantes dans {entree} : {manquantes}")
    proba = modele.predict_proba(df[colonnes])[:, 1]
    df["proba_phishing"] = proba.round(4)
    df["prediction"] = ["phishing" if p >= 0.5 else "légitime" for p in proba]
    df.to_csv(sortie, index=False)
    print(f"{len(df)} sites traités, {int((proba >= 0.5).sum())} signalés phishing -> {sortie}")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        predire(sys.argv[1], sys.argv[2])
    else:
        exemple = os.path.join(RACINE, "data", "exemple_nouveaux_sites.csv")
        if not os.path.exists(exemple):
            brut = pd.read_csv(os.path.join(RACINE, "data", "phishing_uci.csv"))
            brut.drop(columns="Result").sample(50, random_state=7).to_csv(exemple, index=False)
        predire(exemple, os.path.join(RACINE, "data", "predictions.csv"))
