# -*- coding: utf-8 -*-
"""
PhishGuard - Dashboard Streamlit (partie Data Analyst)

Lancer (dans l'invite Anaconda, depuis le dossier du fichier) :
    pip install streamlit scikit-learn xgboost seaborn
    streamlit run dashboard_phishing.py

- L'onglet "Performance" affiche les résultats du Data Scientist
  (scientist/metriques.json). S'ils sont absents, un RandomForest de secours est entraîné.
- La prédiction d'URL utilise le modèle "URL seule" exporté par le Data Scientist
  (scientist/modele_url.pkl), entraîné sur les 9 indices lisibles dans une URL.
- L'onglet "Modèle complet" utilise scientist/modele_final.pkl (XGBoost, 30 variables)
  sur les sites du jeu de test.
"""

import os
import re
import json
import ipaddress
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_auc_score)

# /!\ Codage de la cible : d'après la doc UCI, -1 = phishing. À confirmer avec le groupe.
CODE_PHISHING = -1
ICI = os.path.dirname(os.path.abspath(__file__))
CSV_LOCAL = os.path.join(ICI, "..", "data", "phishing_uci.csv")
DOSSIER_SCIENTIST = os.path.join(ICI, "..", "scientist")

st.set_page_config(page_title="PhishGuard", page_icon="🛡️", layout="wide")


# ---------------------------------------------------------------- Données
@st.cache_data
def charger_donnees():
    if os.path.exists(CSV_LOCAL):
        df = pd.read_csv(CSV_LOCAL)
    else:
        from ucimlrepo import fetch_ucirepo
        data = fetch_ucirepo(id=327)
        df = data.data.features.copy()
        df["Result"] = data.data.targets.iloc[:, 0].values
        df.to_csv(CSV_LOCAL, index=False)   # copie locale pour la soutenance (sans internet)
    df["est_phishing"] = (df["Result"] == CODE_PHISHING).astype(int)
    return df


def trouver_colonne(colonnes, *mots):
    """Retrouve une colonne dont le nom contient tous les mots (insensible à la casse)."""
    for c in colonnes:
        nom = c.lower()
        if all(m in nom for m in mots):
            return c
    return None


# Variables calculables depuis l'URL seule : clé interne -> mots pour retrouver la colonne.
# "Prefix_Suffix" (tiret dans le domaine) est volontairement exclu : dans ce dataset,
# AUCUN site sans tiret n'est du phishing (0 %), un biais qui ferait passer pour
# légitime toute URL sans tiret (adresse IP, bit.ly…). Le tiret reste affiché comme indice.
VARIABLES_URL = {
    "ip": ("ip",),
    "longueur": ("url_length",),
    "raccourcisseur": ("short",),
    "arobase": ("at_symbol",),
    "double_slash": ("double_slash",),
    "sous_domaines": ("sub_domain",),
    "https": ("ssl",),
    "port": ("port",),
    "https_dans_domaine": ("https_token",),
}

LIBELLES = {
    "ip": "Adresse IP à la place du nom de domaine",
    "longueur": "Longueur de l'URL",
    "raccourcisseur": "Service de raccourcissement (bit.ly…)",
    "arobase": "Présence d'un « @ »",
    "double_slash": "Redirection « // » dans le chemin",
    "tiret": "Tiret « - » dans le domaine",
    "sous_domaines": "Nombre de sous-domaines",
    "https": "Connexion HTTPS",
    "port": "Port non standard",
    "https_dans_domaine": "« https » écrit dans le domaine",
}

RACCOURCISSEURS = ("bit.ly", "goo.gl", "tinyurl.com", "ow.ly", "t.co", "is.gd",
                   "buff.ly", "adf.ly", "bitly.com", "cutt.ly", "shorturl.at", "rb.gy",
                   "tiny.cc", "t.ly")


def extraire_variables_url(url):
    """Code l'URL comme dans le dataset UCI : 1 = légitime, 0 = suspect, -1 = phishing."""
    url = url.strip()
    if not re.match(r"^[a-zA-Z]+://", url):
        url = "http://" + url
    p = urlparse(url)
    hote = (p.hostname or "").lower()

    try:
        ipaddress.ip_address(hote)
        a_ip = True
    except ValueError:
        a_ip = bool(re.search(r"0x[0-9a-f]+", hote))

    n = len(url)
    domaine_sans_www = hote[4:] if hote.startswith("www.") else hote
    nb_points = domaine_sans_www.count(".")

    return {
        "ip": -1 if a_ip else 1,
        "longueur": 1 if n < 54 else (0 if n <= 75 else -1),
        "raccourcisseur": -1 if any(domaine_sans_www == s or domaine_sans_www.endswith("." + s)
                                    for s in RACCOURCISSEURS) else 1,
        "arobase": -1 if "@" in url else 1,
        "double_slash": -1 if url.rfind("//") > 7 else 1,
        "tiret": -1 if "-" in hote else 1,
        "sous_domaines": 1 if (a_ip or nb_points <= 1) else (0 if nb_points == 2 else -1),
        "https": 1 if p.scheme == "https" else -1,
        "port": -1 if p.port not in (None, 80, 443) else 1,
        "https_dans_domaine": -1 if "https" in hote else 1,
    }


# ---------------------------------------------------------------- Modèles
@st.cache_resource
def modele_complet(df):
    """Résultats du modèle final. On lit d'abord ceux du Data Scientist
    (scientist/metriques.json, calculés sur un jeu de test SANS doublons).
    Sinon, on entraîne un RandomForest de secours."""
    chemin_json = os.path.join(DOSSIER_SCIENTIST, "metriques.json")
    if os.path.exists(chemin_json):
        with open(chemin_json, encoding="utf-8") as f:
            m = json.load(f)
        metriques = {k: m[k] for k in ("Exactitude", "Précision", "Rappel", "F1", "AUC")}
        mc = np.array(m["matrice_confusion"])
        importances = None
        chemin_imp = os.path.join(DOSSIER_SCIENTIST, "importance_permutation.csv")
        if os.path.exists(chemin_imp):
            importances = pd.read_csv(chemin_imp, index_col=0)["importance"]
        source = (f"Modèle final du Data Scientist : {m['modele']} · seuil de décision "
                  f"{m.get('seuil', 0.5):.2f} · jeu de test de {m['n_test']} sites uniques")
        return source, metriques, mc, importances

    d = df.drop_duplicates(subset=[c for c in df.columns if c != "est_phishing"])
    features = [c for c in d.columns if c not in ("Result", "est_phishing")]
    X, y = d[features], d["est_phishing"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                              stratify=y, random_state=42)
    modele = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    modele.fit(X_tr, y_tr)
    y_pred = modele.predict(X_te)
    metriques = {
        "Exactitude": accuracy_score(y_te, y_pred),
        "Précision": precision_score(y_te, y_pred),
        "Rappel": recall_score(y_te, y_pred),
        "F1": f1_score(y_te, y_pred),
        "AUC": roc_auc_score(y_te, modele.predict_proba(X_te)[:, 1]),
    }
    importances = pd.Series(modele.feature_importances_, index=features)
    return ("RandomForest de secours (le fichier scientist/metriques.json est absent)",
            metriques, confusion_matrix(y_te, y_pred), importances)


@st.cache_resource
def modele_url(df):
    """Modèle "URL seule" exporté par le Data Scientist (scientist/modele_url.pkl).
    S'il est absent, un modèle de secours est entraîné ici."""
    correspondance = {}
    for cle, mots in VARIABLES_URL.items():
        col = trouver_colonne(df.columns, *mots)
        if col:
            correspondance[cle] = col
    chemin = os.path.join(DOSSIER_SCIENTIST, "modele_url.pkl")
    chemin_json = os.path.join(DOSSIER_SCIENTIST, "metriques.json")
    if os.path.exists(chemin):
        import joblib
        m = joblib.load(chemin)
        colonnes = list(m.feature_names_in_)
        inverse = {v: k for k, v in correspondance.items()}
        cles = [inverse[c] for c in colonnes]
        acc = None
        if os.path.exists(chemin_json):
            with open(chemin_json, encoding="utf-8") as f:
                acc = json.load(f).get("modele_url", {}).get("Exactitude")
        return m, cles, colonnes, acc, "modèle du Data Scientist (scientist/modele_url.pkl)"

    cles = list(correspondance)
    colonnes = [correspondance[k] for k in cles]
    d = df.drop_duplicates()   # sans doublons, pour un score honnête
    X, y = d[colonnes], d["est_phishing"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                              stratify=y, random_state=42)
    m = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    m.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, m.predict(X_te))
    return m, cles, colonnes, acc, "modèle de secours (scientist/modele_url.pkl absent)"


@st.cache_resource
def modele_complet_pkl():
    chemin = os.path.join(DOSSIER_SCIENTIST, "modele_final.pkl")
    if not os.path.exists(chemin):
        return None
    import joblib
    return joblib.load(chemin)


@st.cache_data
def jeu_de_test(df):
    """Le jeu de test préparé par le Data Engineer (data/processed/test.parquet),
    le même que celui sur lequel le Data Scientist a évalué le modèle."""
    chemin = os.path.join(ICI, "..", "data", "processed", "test.parquet")
    if os.path.exists(chemin):
        test = pd.read_parquet(chemin)
        return test.drop(columns="label").reset_index(drop=True), test["label"].reset_index(drop=True)
    d = df.drop(columns="est_phishing").drop_duplicates().reset_index(drop=True)
    X = d.drop(columns="Result")
    y = (d["Result"] == CODE_PHISHING).astype(int)
    _, X_te, _, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    return X_te.reset_index(drop=True), y_te.reset_index(drop=True)


@st.cache_data
def seuil_decision():
    """Seuil choisi par le Data Scientist pour détecter au moins 97 % des phishings."""
    chemin = os.path.join(DOSSIER_SCIENTIST, "metriques.json")
    if os.path.exists(chemin):
        with open(chemin, encoding="utf-8") as f:
            return float(json.load(f).get("seuil", 0.5))
    return 0.5


# ---------------------------------------------------------------- Interface
st.title("🛡️ PhishGuard — Détection de phishing")
st.caption("Prototype SOC · Dataset UCI Phishing Websites · 11 055 sites")

try:
    df = charger_donnees()
except Exception as e:
    st.error(f"Impossible de charger les données : {e}\n\n"
             f"Vérifie ta connexion internet, ou place le fichier {CSV_LOCAL} à côté du script.")
    st.stop()

onglet1, onglet4, onglet2, onglet3 = st.tabs(["🔍 Analyser une URL",
                                               "🧪 Modèle complet (.pkl)",
                                               "📊 Statistiques du dataset",
                                               "🎯 Performance du modèle"])

# ---- Onglet 1 : prédiction
with onglet1:
    m_url, cles_url, cols_url, acc_url, source_url = modele_url(df)
    url = st.text_input("Colle une URL à analyser",
                        placeholder="http://paypal-secure-login.verify-account.com/@update")
    if url:
        vals = extraire_variables_url(url)
        x = pd.DataFrame([[vals[k] for k in cles_url]], columns=cols_url)
        proba = m_url.predict_proba(x)[0][list(m_url.classes_).index(1)]

        if proba >= 0.5:
            st.error(f"🚨 **PHISHING** — confiance {proba:.0%}")
        else:
            st.success(f"✅ **LÉGITIME** — confiance {1 - proba:.0%}")
        st.progress(float(proba), text=f"Score de risque : {proba:.0%}")

        st.subheader("Pourquoi ?")
        imp = dict(zip(cles_url, m_url.feature_importances_))
        lignes = []
        for k in sorted(cles_url, key=lambda c: -imp[c]):
            v = vals[k]
            etat = "🔴 Suspect" if v == -1 else ("🟠 Douteux" if v == 0 else "🟢 Normal")
            lignes.append({"Indice": LIBELLES[k], "État": etat,
                           "Poids dans le modèle": f"{imp[k]:.0%}"})
        if vals["tiret"] == -1:
            lignes.append({"Indice": LIBELLES["tiret"], "État": "🔴 Suspect",
                           "Poids dans le modèle": "indice affiché seulement"})
        st.dataframe(pd.DataFrame(lignes), hide_index=True)

    texte_acc = f" (exactitude {acc_url:.1%} sur le jeu de test)" if acc_url else ""
    st.info(f"Prédiction faite par le {source_url}, qui n'utilise que les {len(cles_url)} "
            f"indices lisibles dans l'URL{texte_acc}. Le modèle complet à 30 variables "
            f"(onglet « Modèle complet ») a besoin du WHOIS, du trafic et du contenu de la page.")

# ---- Onglet 4 : modèle complet du Data Scientist sur les sites de test
with onglet4:
    modele = modele_complet_pkl()
    if modele is None:
        st.warning("Le fichier scientist/modele_final.pkl est absent : lance d'abord "
                   "« python run_pipeline.py » (ou relancer_tout.bat).")
    else:
        X_te, y_te = jeu_de_test(df)
        st.write(f"Le modèle final du Data Scientist (XGBoost, 30 variables) sur les "
                 f"{len(X_te)} sites du jeu de test, qu'il n'a jamais vus. Alerte dès que "
                 f"le score dépasse {seuil_decision():.0%} : on préfère quelques fausses "
                 f"alertes à un phishing raté.")
        if "site" not in st.session_state:
            st.session_state.site = 0
        c1, c2 = st.columns([3, 1])
        with c2:
            if st.button("🎲 Site au hasard"):
                st.session_state.site = int(np.random.randint(len(X_te)))
        with c1:
            i = st.number_input("Numéro du site de test", 0, len(X_te) - 1,
                                key="site", step=1)
        x = X_te.iloc[[i]][list(modele.feature_names_in_)]
        proba = float(modele.predict_proba(x)[0, 1])
        seuil = seuil_decision()
        verite = "Phishing" if y_te.iloc[i] == 1 else "Légitime"
        if proba >= seuil:
            st.error(f"🚨 **PHISHING** — confiance {proba:.0%}  ·  réalité : {verite}")
        else:
            st.success(f"✅ **LÉGITIME** — confiance {1 - proba:.0%}  ·  réalité : {verite}")
        st.progress(proba, text=f"Score de risque : {proba:.0%} "
                                f"(alerte à partir de {seuil:.0%})")

        st.subheader("Les indices qui pèsent le plus")
        chemin_imp = os.path.join(DOSSIER_SCIENTIST, "importance_permutation.csv")
        if os.path.exists(chemin_imp):
            ordre = pd.read_csv(chemin_imp, index_col=0)["importance"].sort_values(ascending=False)
        else:
            ordre = pd.Series(modele.feature_importances_, index=modele.feature_names_in_)
            ordre = ordre.sort_values(ascending=False)
        lignes = []
        for var in ordre.index[:10]:
            v = int(x[var].iloc[0])
            etat = "🔴 Suspect" if v == -1 else ("🟠 Douteux" if v == 0 else "🟢 Normal")
            lignes.append({"Indice": var, "Valeur": v, "État": etat})
        st.dataframe(pd.DataFrame(lignes), hide_index=True)

# ---- Onglet 2 : statistiques
with onglet2:
    n = len(df)
    n_phish = int(df["est_phishing"].sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Sites analysés", f"{n:,}".replace(",", " "))
    c2.metric("Sites de phishing", f"{n_phish:,}".replace(",", " "), f"{n_phish / n:.1%}")
    c3.metric("Variables", len(df.columns) - 2)

    col_g, col_d = st.columns(2)
    with col_g:
        fig, ax = plt.subplots(figsize=(5, 4))
        df["est_phishing"].map({1: "Phishing", 0: "Légitime"}).value_counts().plot(
            kind="pie", autopct="%1.1f%%", colors=["#5cb85c", "#d9534f"], ax=ax)
        ax.set_ylabel("")
        ax.set_title("Répartition des sites")
        st.pyplot(fig)

    features = [c for c in df.columns if c not in ("Result", "est_phishing")]
    corr = df[features].corrwith(df["est_phishing"]).sort_values(key=abs, ascending=False)
    with col_d:
        fig, ax = plt.subplots(figsize=(5, 4))
        top = corr.head(10).sort_values()
        top.plot(kind="barh", color=["#d9534f" if v > 0 else "#5cb85c" for v in top], ax=ax)
        ax.set_title("Top 10 des variables liées au phishing")
        ax.set_xlabel("Corrélation avec le phishing")
        st.pyplot(fig)

    st.subheader("Taux de phishing selon une variable")
    choix = st.selectbox("Variable", corr.index.tolist())
    t = (df.groupby(choix)["est_phishing"].mean() * 100).rename("% de phishing")
    st.bar_chart(t)

# ---- Onglet 3 : performance
with onglet3:
    source, met, mc, importances = modele_complet(df)
    st.caption(source)
    cols = st.columns(5)
    for col, (nom, val) in zip(cols, met.items()):
        col.metric(nom, "—" if val is None else f"{val:.1%}")

    col_g, col_d = st.columns(2)
    with col_g:
        fig, ax = plt.subplots(figsize=(4.5, 4))
        sns.heatmap(mc, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Légitime", "Phishing"],
                    yticklabels=["Légitime", "Phishing"])
        ax.set_xlabel("Prédit")
        ax.set_ylabel("Réel")
        ax.set_title("Matrice de confusion")
        st.pyplot(fig)
    with col_d:
        if importances is not None:
            fig, ax = plt.subplots(figsize=(5, 4))
            importances.sort_values().tail(10).plot(kind="barh", color="#337ab7", ax=ax)
            ax.set_title("Variables les plus importantes")
            ax.set_ylabel("")
            st.pyplot(fig)

    fn = mc[1, 0]
    st.warning(f"⚠️ {fn} sites de phishing ont été classés légitimes (faux négatifs) : "
               f"dans un SOC, c'est l'erreur la plus coûteuse.")
