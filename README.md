# PhishGuard — Détection automatique de phishing

Projet Conférence Industrielle — M1 Cybersécurité & Data Science — 2026/2027

## Équipe

- Data Engineer — Kevin
- Data Scientist — Dmin
- Data Analyst — Mamadou Saliou Diallo

Prototype de SOC : à partir d'une URL, prédire si un site est du phishing et afficher
l'alerte avec ses raisons dans un dashboard.

Données : UCI Machine Learning Repository (fichiers d'origine dans `data/`), « Phishing Websites » (jeu n° 327),
11 055 sites, 30 indices codés -1 / 0 / 1. Cible `Result` : **-1 = phishing, 1 = légitime**.

## Le plus simple (Windows + Anaconda)

- Double-cliquer sur `lancer_dashboard.bat` : installe ce qui manque et ouvre le dashboard.
- Double-cliquer sur `relancer_tout.bat` : refait toute la chaîne (données, analyse, modèles, prédictions).

## Installation (une fois)

```
pip install -r requirements.txt
```

Versions testées : Python 3.13, pandas 3.0, numpy 2.5, scikit-learn 1.9 (et 1.8), xgboost 3.4, streamlit 1.68, pyspark 4.3. Les fichiers `.pkl` dépendent de la version de scikit-learn : après installation, lancer `python run_pipeline.py` (ou `relancer_tout.bat`) pour les recréer.

PySpark demande Java 17 (`JAVA_HOME`). Les `.bat` l'utilisent automatiquement s'il est dans `%USERPROFILE%\.jdks\temurin-17*`. Sans Java, les étapes Spark sont sautées et le reste tourne.

## Tout relancer en une commande

```
python run_pipeline.py
```

Puis le dashboard :

```
streamlit run analyst/dashboard_phishing.py
```

## Organisation

| Dossier | Rôle | Contenu |
|---|---|---|
| `data/` | — | `phishing_uci.csv` (brut), `processed/` (Parquet train/test + rapport qualité), `predictions.csv` |
| `engineer/` | Data Engineer | **`engineer.ipynb`** (notebook), `ingestion.py` (jeu UCI → `data/phishing_uci.csv`), `pipeline_spark.py` (PySpark : ingestion, contrôle qualité, nettoyage, split, Parquet), `inference_batch.py` |
| `scientist/` | Data Scientist | **`scientist.ipynb`** (notebook : EDA + modèles), `modelisation_spark.py` (Spark MLlib : 3 modèles en CV, `metriques_spark.json`), `modelisation.py` (4 modèles en CV 5 plis, GridSearch, évaluation, permutation), `metriques.json` ; `modele_final.pkl` est recréé par `python run_pipeline.py` (non versionné) |
| `analyst/` | Data Analyst | **`analyst.ipynb`** (notebook), `analyse_spark.py` (Spark SQL), `analyse_phishing.py` (stats descriptives + figures), `dashboard_phishing.py` (Streamlit : utilise `scientist/modele_url.pkl` pour les URL collées et `scientist/modele_final.pkl` sur les sites de test) |
| `slides/` | — | PowerPoint de la soutenance, figures + captures de secours du dashboard (`demo_1` à `demo_4`) |

## Résultats clés

- 11 055 lignes dont **5 206 doublons** : supprimés avant le découpage train/test, sinon les scores sont gonflés.
- Découpage train/test reproductible fait par le pipeline Spark (hachage des lignes, 80/20 stratifié) : 4 680 sites d'entraînement, 1 169 de test, dans `data/processed/*.parquet`. Le Data Scientist lit ces fichiers.
- Modèle final : **XGBoost** (learning_rate 0.05, max_depth 6, 600 arbres), meilleur des 4 modèles en validation croisée (F1 95,1 %, AUC 0,992).
- Seuil de décision **0,27** au lieu de 0,5, choisi en validation croisée pour détecter au moins 97 % des phishings (rater un phishing coûte plus cher qu'une fausse alerte).
- Sur les 1 169 sites de test, au seuil 0,27 : exactitude 94,4 %, précision 93,4 %, **rappel 96,0 %**, F1 94,7 %, AUC 0,991 (24 phishings manqués sur 603, 41 fausses alertes sur 566). Au seuil 0,5 on aurait eu 35 phishings manqués.
- Avec Spark MLlib, sur le même découpage : les modèles à arbres devancent la régression logistique (AUC en CV : RF 0,989, LR 0,976).
- Indices les plus importants : `URL_of_Anchor`, `SSLfinal_State`, `Prefix_Suffix`, `web_traffic`.

## Limites

- Données anciennes ; le phishing a évolué depuis.
- La démo « coller une URL » utilise un modèle à 9 indices lisibles dans l'URL (exactitude 89,7 %, contre 94,4 % pour le modèle complet) ;
  les autres indices demandent WHOIS, trafic, contenu de la page.
- Dans ce jeu, aucun site sans tiret dans le domaine n'est du phishing : biais exclu du modèle URL.
