# -*- coding: utf-8 -*-
"""
PhishGuard - Partie Data Engineer : pipeline PySpark

Étapes :
  1. Ingestion   : lecture du CSV brut (data/phishing_uci.csv)
  2. Contrôle    : schéma, valeurs manquantes, valeurs hors {-1, 0, 1}, doublons
  3. Préparation : cible -1/1 -> 0/1 (1 = phishing), suppression des doublons
  4. Découpage   : train/test stratifié 80/20, reproductible (empreinte de chaque site)
  5. Stockage    : Parquet dans data/processed/ + rapport qualité JSON

Prérequis : pip install pyspark   (et Java 17 installé)
Sous Windows, l'écriture Parquet de Spark demande winutils.exe : si elle échoue,
le script enregistre automatiquement les Parquet avec pandas (pyarrow).
"""

import os
import json
import shutil
from pyspark.sql import SparkSession, Window, functions as F

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.abspath(os.path.join(ICI, ".."))
BRUT = os.path.join(RACINE, "data", "phishing_uci.csv")
SORTIE = os.path.join(RACINE, "data", "processed")
CODE_PHISHING = -1   # codage UCI : -1 = phishing


def main():
    os.makedirs(SORTIE, exist_ok=True)
    spark = (SparkSession.builder.appName("PhishGuard-pipeline")
             .master("local[*]").config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")

    # 1. Ingestion
    df = spark.read.csv(BRUT, header=True, inferSchema=True)
    features = [c for c in df.columns if c != "Result"]
    n_brut = df.count()

    # 2. Contrôle qualité
    manquants = df.select([F.sum(F.col(c).isNull().cast("int")).alias(c)
                           for c in df.columns]).first().asDict()
    hors_domaine = df.select([F.sum((~F.col(c).isin(-1, 0, 1)).cast("int")).alias(c)
                              for c in df.columns]).first().asDict()
    n_unique = df.dropDuplicates().count()

    # 3. Préparation
    propre = (df.dropDuplicates()
                .withColumn("label", (F.col("Result") == CODE_PHISHING).cast("int"))
                .drop("Result"))

    # 4. Découpage stratifié 80/20, reproductible sur n'importe quelle machine :
    #    chaque site reçoit une empreinte (hash) calculée à partir de ses 30 valeurs ;
    #    dans chaque classe, on trie par empreinte et 1 site sur 5 va dans le test.
    #    Même part de phishing dans les deux jeux, et toujours les mêmes sites.
    w = Window.partitionBy("label").orderBy("_h")
    propre = (propre.withColumn("_h", F.xxhash64(*features))
                    .withColumn("_rang", F.row_number().over(w)))
    test = propre.filter(F.col("_rang") % 5 == 0)
    train = propre.filter(F.col("_rang") % 5 != 0)
    train = train.orderBy("_h").drop("_h", "_rang")
    test = test.orderBy("_h").drop("_h", "_rang")

    # 5. Stockage Parquet (lu ensuite par le Data Scientist et par Spark MLlib)
    for nom, d in (("train", train), ("test", test)):
        chemin = os.path.join(SORTIE, f"{nom}.parquet")
        try:
            d.coalesce(1).write.mode("overwrite").parquet(chemin)
        except Exception:
            # Windows sans winutils.exe : on écrit le même Parquet avec pandas
            shutil.rmtree(chemin, ignore_errors=True)
            d.toPandas().to_parquet(chemin, index=False)

    rapport = {
        "lignes_brutes": n_brut,
        "lignes_uniques": n_unique,
        "doublons_supprimes": n_brut - n_unique,
        "variables": len(features),
        "valeurs_manquantes": int(sum(v or 0 for v in manquants.values())),
        "valeurs_hors_domaine": int(sum(v or 0 for v in hors_domaine.values())),
        "train": train.count(),
        "test": test.count(),
        "taux_phishing_train": round(train.agg(F.avg("label")).first()[0], 4),
        "taux_phishing_test": round(test.agg(F.avg("label")).first()[0], 4),
    }
    with open(os.path.join(SORTIE, "rapport_qualite.json"), "w", encoding="utf-8") as f:
        json.dump(rapport, f, indent=2, ensure_ascii=False)
    print(json.dumps(rapport, indent=2, ensure_ascii=False))
    spark.stop()


if __name__ == "__main__":
    main()
