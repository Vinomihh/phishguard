# -*- coding: utf-8 -*-
"""
PhishGuard - Partie Data Scientist
Comparaison de 4 modèles, réglage du meilleur, évaluation et export du modèle final.

Lancer : python modelisation.py   (ou cellule par cellule dans Spyder)
Prérequis : pip install scikit-learn xgboost matplotlib seaborn joblib

Données : le Data Scientist part des fichiers préparés par le Data Engineer
(data/processed/train.parquet et test.parquet : doublons supprimés, cible 0/1,
découpage 80/20 stratifié et reproductible). Si ces fichiers sont absents,
lancer d'abord engineer/pipeline_spark.py.

Seuil de décision : dans un SOC, rater un phishing coûte plus cher qu'une fausse
alerte. On choisit donc le seuil (au lieu de 0,5 par défaut) pour détecter au moins
97 % des phishings en validation croisée sur le train, puis on le vérifie sur le test.
"""

# %% 1. Imports et données
import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import (StratifiedKFold, cross_validate,
                                     cross_val_predict, GridSearchCV)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, RocCurveDisplay,
                             PrecisionRecallDisplay)
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier

ICI = os.path.dirname(os.path.abspath(__file__))
os.chdir(ICI)
os.makedirs("figures", exist_ok=True)
sns.set_theme(style="whitegrid")

# Fichiers du Data Engineer (label : 1 = phishing, 0 = légitime)
DONNEES = os.path.join(ICI, "..", "data", "processed")
train = pd.read_parquet(os.path.join(DONNEES, "train.parquet"))
test = pd.read_parquet(os.path.join(DONNEES, "test.parquet"))
X_train, y_train = train.drop(columns="label"), train["label"]
X_test, y_test = test[X_train.columns], test["label"]
X = pd.concat([X_train, X_test], ignore_index=True)
y = pd.concat([y_train, y_test], ignore_index=True)
print(f"Train : {len(X_train)} sites · Test : {len(X_test)} sites · "
      f"{y_train.mean():.1%} / {y_test.mean():.1%} de phishing")
RAPPEL_VISE = 0.97

# %% 2. Comparaison de 4 modèles en validation croisée stratifiée (5 plis)
modeles = {
    "Régression logistique": LogisticRegression(max_iter=2000),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "XGBoost": XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                             eval_metric="logloss", random_state=42, n_jobs=-1),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = {"accuracy": "accuracy", "precision": "precision",
          "recall": "recall", "f1": "f1", "roc_auc": "roc_auc"}

lignes = []
for nom, m in modeles.items():
    r = cross_validate(m, X_train, y_train, cv=cv, scoring=scores, n_jobs=-1)
    lignes.append({"modele": nom,
                   **{k: r[f"test_{k}"].mean() for k in scores},
                   "f1_ecart_type": r["test_f1"].std()})
    print(f"{nom:25s} F1 = {r['test_f1'].mean():.3f}")
comparaison = pd.DataFrame(lignes).sort_values("f1", ascending=False)
comparaison.to_csv("comparaison_modeles.csv", index=False)
print(comparaison.round(3).to_string(index=False))

# %% 3. Réglage léger (GridSearch) du meilleur modèle
meilleur = comparaison.iloc[0]["modele"]
grilles = {
    "Random Forest": {"n_estimators": [300, 600], "max_depth": [None, 20],
                      "min_samples_leaf": [1, 2]},
    "XGBoost": {"n_estimators": [300, 600], "max_depth": [4, 6, 8],
                "learning_rate": [0.05, 0.1]},
    "Gradient Boosting": {"n_estimators": [200, 400], "max_depth": [3, 5],
                          "learning_rate": [0.05, 0.1]},
    "Régression logistique": {"C": [0.1, 1, 10]},
}
recherche = GridSearchCV(modeles[meilleur], grilles[meilleur], cv=cv,
                         scoring="f1", n_jobs=-1)
recherche.fit(X_train, y_train)
modele_final = recherche.best_estimator_
print("Meilleur modèle :", meilleur, recherche.best_params_)

# %% 4. Choix du seuil de décision (sur le train uniquement, en validation croisée)
# Probabilités "hors pli" : chaque site du train est prédit par un modèle qui ne l'a pas vu.
proba_oof = cross_val_predict(modele_final, X_train, y_train, cv=cv,
                              method="predict_proba", n_jobs=-1)[:, 1]
seuils = np.round(np.arange(0.05, 0.951, 0.01), 2)
rappels = np.array([recall_score(y_train, proba_oof >= s) for s in seuils])
# le seuil le plus haut (donc le moins de fausses alertes) qui atteint le rappel visé
seuil = float(seuils[rappels >= RAPPEL_VISE].max()) if (rappels >= RAPPEL_VISE).any() else 0.5
print(f"Seuil choisi : {seuil:.2f} (rappel en validation croisée >= {RAPPEL_VISE:.0%})")

# %% 5. Évaluation sur le jeu de test (jamais vu pendant l'entraînement)
y_proba = modele_final.predict_proba(X_test)[:, 1]


def mesures(seuil_decision):
    y_pred = (y_proba >= seuil_decision).astype(int)
    return {
        "Exactitude": accuracy_score(y_test, y_pred),
        "Précision": precision_score(y_test, y_pred),
        "Rappel": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "AUC": roc_auc_score(y_test, y_proba),
        "matrice_confusion": confusion_matrix(y_test, y_pred).tolist(),
    }


au_seuil = mesures(seuil)
mc = np.array(au_seuil["matrice_confusion"])
metriques = {
    "modele": meilleur,
    "parametres": {k: (v if v is None or isinstance(v, (int, float, str)) else str(v))
                   for k, v in recherche.best_params_.items()},
    "seuil": seuil,
    **au_seuil,
    "seuil_0_5": mesures(0.5),
    "n_train": int(len(y_train)),
    "n_test": int(len(y_test)),
}
print(json.dumps(metriques, indent=2, ensure_ascii=False))
with open("metriques.json", "w", encoding="utf-8") as f:
    json.dump(metriques, f, indent=2, ensure_ascii=False)

plt.figure(figsize=(5, 4))
sns.heatmap(mc, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Légitime", "Phishing"], yticklabels=["Légitime", "Phishing"])
plt.xlabel("Prédit"); plt.ylabel("Réel")
plt.title(f"Matrice de confusion — {meilleur}, seuil {seuil:.2f}")
plt.tight_layout(); plt.savefig("figures/matrice_confusion.png", dpi=150); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
RocCurveDisplay.from_predictions(y_test, y_proba, ax=ax[0], name=meilleur)
ax[0].set_title("Courbe ROC")
PrecisionRecallDisplay.from_predictions(y_test, y_proba, ax=ax[1], name=meilleur)
ax[1].set_title("Précision-rappel")
plt.tight_layout(); plt.savefig("figures/roc_precision_rappel.png", dpi=150); plt.close()

# %% 6. Importance des variables (par permutation, sur le jeu de test)
perm = permutation_importance(modele_final, X_test, y_test, scoring="f1",
                              n_repeats=10, random_state=42, n_jobs=-1)
imp = pd.Series(perm.importances_mean, index=X.columns).sort_values(ascending=False)
imp.to_csv("importance_permutation.csv", header=["importance"])
print(imp.head(10).round(4))
plt.figure(figsize=(7, 5))
imp.head(10).sort_values().plot(kind="barh", color="#2563EB")
plt.title("Top 10 des variables (importance par permutation)")
plt.xlabel("Baisse du F1 quand la variable est mélangée")
plt.tight_layout(); plt.savefig("figures/importance_permutation.png", dpi=150); plt.close()

# %% 7. Export du modèle final (réentraîné sur toutes les données uniques)
modele_final.fit(X, y)
joblib.dump(modele_final, "modele_final.pkl")
print("Modèle exporté : scientist/modele_final.pkl")

# %% 8. Modèle "URL seule" pour la démo du dashboard
# Une URL collée ne donne que 9 des 30 indices (les autres demandent WHOIS, trafic,
# contenu de la page). On entraîne donc un 2e modèle sur ces 9 indices, exporté
# en .pkl pour le dashboard du Data Analyst.
# Prefix_Suffix (tiret dans le domaine) est exclu : dans ce jeu, AUCUN site sans
# tiret n'est du phishing, un biais qui ferait passer pour légitime toute URL sans tiret.
COLS_URL = ["having_IP_Address", "URL_Length", "Shortining_Service", "having_At_Symbol",
            "double_slash_redirecting", "having_Sub_Domain", "SSLfinal_State", "port",
            "HTTPS_token"]
Xu_train, Xu_test = X_train[COLS_URL], X_test[COLS_URL]
modele_url = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
modele_url.fit(Xu_train, y_train)
acc_url = accuracy_score(y_test, modele_url.predict(Xu_test))
print(f"Modèle URL seule : exactitude {acc_url:.3f} sur le jeu de test")
metriques["modele_url"] = {"variables": COLS_URL, "Exactitude": acc_url}
with open("metriques.json", "w", encoding="utf-8") as f:
    json.dump(metriques, f, indent=2, ensure_ascii=False)
modele_url.fit(X[COLS_URL], y)
joblib.dump(modele_url, "modele_url.pkl")
print("Modèle exporté : scientist/modele_url.pkl")
