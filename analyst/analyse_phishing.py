# -*- coding: utf-8 -*-
"""
PhishGuard - Partie Data Analyst
Analyse descriptive du dataset UCI "Phishing Websites" (id 327)

Dans Spyder : exécute cellule par cellule avec Ctrl+Entrée (chaque "# %%" est une cellule).
Avant la 1re exécution, dans la console Anaconda :
    pip install seaborn
Les graphiques sont enregistrés dans le dossier "figures/" (pour les slides).
"""

# %% 1. Imports et chargement
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("figures", exist_ok=True)
sns.set_theme(style="whitegrid")

# Lit la copie locale du dataset (dossier data/), sinon la télécharge depuis l'UCI
CHEMIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "phishing_uci.csv")
if os.path.exists(CHEMIN):
    df = pd.read_csv(CHEMIN)
else:
    from ucimlrepo import fetch_ucirepo
    data = fetch_ucirepo(id=327)
    df = data.data.features.copy()
    df["Result"] = data.data.targets.iloc[:, 0].values
X = df.drop(columns="Result")

print(df.shape)          # attendu : (11055, 31)
print(df.head())

# %% 2. Qualité des données
print("Valeurs manquantes :", df.isna().sum().sum())
print("Doublons :", df.duplicated().sum())
print("\nValeurs possibles par variable :")
for col in df.columns:
    print(f"  {col}: {sorted(df[col].unique())}")

# %% 3. Codage de la cible  /!\ À VÉRIFIER DANS LA DOC UCI
# Dans la documentation d'origine, -1 = phishing et 1 = légitime.
# Le message du groupe dit l'inverse : confirmez-le avec le Data Scientist
# et changez la ligne ci-dessous si besoin.
CODE_PHISHING = -1
df["Classe"] = df["Result"].map(
    {CODE_PHISHING: "Phishing", -CODE_PHISHING: "Légitime"}
)

# %% 4. Distribution de la cible
compte = df["Classe"].value_counts()
pct = df["Classe"].value_counts(normalize=True) * 100
print(pd.DataFrame({"Nombre": compte, "%": pct.round(1)}))

plt.figure(figsize=(5, 4))
ax = sns.countplot(data=df, x="Classe", hue="Classe",
                   palette={"Phishing": "#d9534f", "Légitime": "#5cb85c"})
for c in ax.containers:
    ax.bar_label(c)
plt.title("Répartition des sites : phishing vs légitimes")
plt.xlabel("")
plt.ylabel("Nombre de sites")
plt.tight_layout()
plt.savefig("figures/01_repartition_cible.png", dpi=150)
plt.show()

# %% 5. Taux de phishing selon la valeur de chaque variable
# Pour chaque variable : % de phishing quand elle vaut -1, 0 ou 1.
# Plus l'écart est grand, plus la variable est "révélatrice".
features = [c for c in X.columns]
df["est_phishing"] = (df["Result"] == CODE_PHISHING).astype(int)

lignes = []
for f in features:
    taux = df.groupby(f)["est_phishing"].mean() * 100
    lignes.append({
        "variable": f,
        "taux_min_%": round(taux.min(), 1),
        "taux_max_%": round(taux.max(), 1),
        "ecart_%": round(taux.max() - taux.min(), 1),
    })
discrim = pd.DataFrame(lignes).sort_values("ecart_%", ascending=False)
print(discrim.to_string(index=False))
discrim.to_csv("figures/variables_discriminantes.csv", index=False)

# %% 6. Top 10 des variables les plus discriminantes (graphique)
top10 = discrim.head(10)
plt.figure(figsize=(8, 5))
sns.barplot(data=top10, y="variable", x="ecart_%", color="#d9534f")
plt.title("Top 10 des indices les plus révélateurs du phishing")
plt.xlabel("Écart du taux de phishing entre les valeurs (points de %)")
plt.ylabel("")
plt.tight_layout()
plt.savefig("figures/02_top10_variables.png", dpi=150)
plt.show()

# %% 7. Zoom sur les 4 variables les plus révélatrices
top4 = discrim["variable"].head(4).tolist()
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for ax, f in zip(axes.ravel(), top4):
    t = (pd.crosstab(df[f], df["Classe"], normalize="index") * 100)
    t.plot(kind="bar", stacked=True, ax=ax,
           color={"Phishing": "#d9534f", "Légitime": "#5cb85c"})
    ax.set_title(f)
    ax.set_xlabel("Valeur (-1 / 0 / 1)")
    ax.set_ylabel("% des sites")
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig("figures/03_zoom_top4.png", dpi=150)
plt.show()

# %% 8. Corrélation de chaque variable avec la cible
corr_cible = (df[features].corrwith(df["est_phishing"])
              .sort_values(key=abs, ascending=False))
print(corr_cible.round(3))

plt.figure(figsize=(7, 9))
corr_cible.sort_values().plot(kind="barh",
    color=["#d9534f" if v > 0 else "#5cb85c" for v in corr_cible.sort_values()])
plt.title("Corrélation avec le phishing\n(rouge = pousse vers phishing)")
plt.xlabel("Corrélation")
plt.tight_layout()
plt.savefig("figures/04_correlation_cible.png", dpi=150)
plt.show()

# %% 9. Carte des corrélations entre variables
plt.figure(figsize=(14, 12))
sns.heatmap(df[features].corr(), cmap="RdBu_r", center=0,
            square=True, cbar_kws={"shrink": 0.7})
plt.title("Corrélations entre les 30 variables")
plt.tight_layout()
plt.savefig("figures/05_heatmap_correlations.png", dpi=150)
plt.show()

# %% 10. Résumé à copier dans les slides
print("=== RÉSUMÉ ===")
print(f"- {len(df)} sites analysés, {compte.get('Phishing', 0)} phishing "
      f"({pct.get('Phishing', 0):.1f} %)")
print(f"- Aucune valeur manquante, {df.duplicated().sum()} doublons")
print("- Variables les plus révélatrices :", ", ".join(top4))
