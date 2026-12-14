# -*- coding: utf-8 -*-
"""
PhishGuard - Ingestion : jeu UCI "Phishing Websites" -> dossier partagé data/

1. Si le fichier d'origine "data/Training Dataset.arff" est présent (copie du
   dépôt GitHub), il est converti en CSV.
2. Sinon, le jeu est téléchargé depuis l'UCI (pip install ucimlrepo).

Sortie : data/phishing_uci.csv (11 055 lignes, 30 variables + "Result")
Lancer : python engineer/ingestion.py
"""

import os
import csv

ICI = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(ICI, "..", "data"))
ARFF = os.path.join(DATA, "Training Dataset.arff")
SORTIE = os.path.join(DATA, "phishing_uci.csv")


def depuis_arff(chemin):
    with open(chemin, encoding="utf-8", errors="ignore") as f:
        lignes = f.read().splitlines()
    colonnes = [l.split()[1] for l in lignes if l.lower().startswith("@attribute")]
    debut = next(i for i, l in enumerate(lignes) if l.lower().startswith("@data"))
    donnees = [l.split(",") for l in lignes[debut + 1:] if l.strip() and not l.startswith("%")]
    return colonnes, donnees


def depuis_uci():
    from ucimlrepo import fetch_ucirepo
    jeu = fetch_ucirepo(id=327)
    df = jeu.data.features.copy()
    df["Result"] = jeu.data.targets.iloc[:, 0].values
    return list(df.columns), df.astype(int).astype(str).values.tolist()


def main():
    os.makedirs(DATA, exist_ok=True)
    if os.path.exists(ARFF):
        colonnes, donnees = depuis_arff(ARFF)
        source = ARFF
    else:
        colonnes, donnees = depuis_uci()
        source = "UCI Machine Learning Repository (jeu n° 327)"
    with open(SORTIE, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(colonnes)
        w.writerows(donnees)
    print(f"Source : {source}")
    print(f"{len(donnees)} lignes, {len(colonnes) - 1} variables -> {SORTIE}")


if __name__ == "__main__":
    main()
