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
- Modèle final : **XGBoost** (learning_rate 0.05, max_depth 4, 600 arbres).
- Sur 1 170 sites de test uniques : exactitude 95,1 %, précision 96,0 %, rappel 94,5 %, F1 95,2 %, AUC 0,993.
- Avec Spark MLlib : les modèles à arbres (Random Forest et Gradient-Boosted Trees, au coude à coude) atteignent une AUC de 0,992 sur le jeu de test.
- Indices les plus importants : `URL_of_Anchor`, `SSLfinal_State`, `web_traffic`, `Prefix_Suffix`.

## Limites

- Données anciennes ; le phishing a évolué depuis.
- La démo « coller une URL » utilise un modèle à 9 indices lisibles dans l'URL (exactitude 87,5 %) ;
  les autres indices demandent WHOIS, trafic, contenu de la page.
- Dans ce jeu, aucun site sans tiret dans le domaine n'est du phishing : biais exclu du modèle URL.
