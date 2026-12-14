# -*- coding: utf-8 -*-
"""
PhishGuard - Modélisation avec Spark MLlib

Lit les Parquet préparés par le pipeline Spark (data/processed/train et test),
compare 3 modèles MLlib en validation croisée (3 plis) et évalue le meilleur
sur le jeu de test.

Lancer après engineer/pipeline_spark.py :
    python scientist/modelisation_spark.py
Sortie : scientist/metriques_spark.json et scientist/comparaison_spark.csv
"""

import os
import json
import time
from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import (LogisticRegression, RandomForestClassifier,
                                       GBTClassifier)
from pyspark.ml.evaluation import (BinaryClassificationEvaluator,
                                   MulticlassClassificationEvaluator)
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.abspath(os.path.join(ICI, ".."))
DONNEES = os.path.join(RACINE, "data", "processed")


def main():
    spark = (SparkSession.builder.appName("PhishGuard-MLlib").master("local[*]")
             .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")

    train = spark.read.parquet(os.path.join(DONNEES, "train.parquet")).cache()
    test = spark.read.parquet(os.path.join(DONNEES, "test.parquet")).cache()
    features = [c for c in train.columns if c != "label"]
    assembleur = VectorAssembler(inputCols=features, outputCol="features")
    print(f"Train : {train.count()} sites · Test : {test.count()} sites · {len(features)} variables")

    auc = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC")
    modeles = {
        "Régression logistique (MLlib)": (
            LogisticRegression(labelCol="label", maxIter=100),
            lambda m: ParamGridBuilder().addGrid(m.regParam, [0.0, 0.01, 0.1]).build()),
        "Random Forest (MLlib)": (
            RandomForestClassifier(labelCol="label", seed=42),
            lambda m: ParamGridBuilder().addGrid(m.numTrees, [100, 200])
                                        .addGrid(m.maxDepth, [10, 15]).build()),
        "Gradient-Boosted Trees (MLlib)": (
            GBTClassifier(labelCol="label", seed=42),
            lambda m: ParamGridBuilder().addGrid(m.maxIter, [50, 100])
                                        .addGrid(m.maxDepth, [5, 7]).build()),
    }

    resultats, meilleurs = [], {}
    for nom, (algo, grille) in modeles.items():
        debut = time.time()
        cv = CrossValidator(estimator=Pipeline(stages=[assembleur, algo]),
                            estimatorParamMaps=grille(algo), evaluator=auc,
                            numFolds=3, seed=42, parallelism=2)
        modele = cv.fit(train)
        meilleurs[nom] = modele.bestModel
        resultats.append({"modele": nom, "auc_cv": max(modele.avgMetrics),
                          "duree_s": round(time.time() - debut, 1)})
        print(f"{nom:35s} AUC (CV 3 plis) = {max(modele.avgMetrics):.4f}")

    resultats.sort(key=lambda r: r["auc_cv"], reverse=True)
    nom_final = resultats[0]["modele"]
    pred = meilleurs[nom_final].transform(test)

    def mc(metrique):
        return MulticlassClassificationEvaluator(labelCol="label", metricName=metrique,
                                                 metricLabel=1.0).evaluate(pred)

    vp = pred.filter((F.col("label") == 1) & (F.col("prediction") == 1)).count()
    fn = pred.filter((F.col("label") == 1) & (F.col("prediction") == 0)).count()
    fp = pred.filter((F.col("label") == 0) & (F.col("prediction") == 1)).count()
    vn = pred.filter((F.col("label") == 0) & (F.col("prediction") == 0)).count()
    metriques = {
        "modele": nom_final,
        "Exactitude": mc("accuracy"),
        "Précision": mc("precisionByLabel"),
        "Rappel": mc("recallByLabel"),
        "F1": mc("fMeasureByLabel"),
        "AUC": auc.evaluate(pred),
        "matrice_confusion": [[vn, fp], [fn, vp]],
        "n_test": vp + fn + fp + vn,
        "comparaison_cv": resultats,
    }
    print(json.dumps(metriques, indent=2, ensure_ascii=False))
    with open(os.path.join(ICI, "metriques_spark.json"), "w", encoding="utf-8") as f:
        json.dump(metriques, f, indent=2, ensure_ascii=False)
    with open(os.path.join(ICI, "comparaison_spark.csv"), "w", encoding="utf-8") as f:
        f.write("modele,auc_cv,duree_s\n")
        for r in resultats:
            f.write(f"{r['modele']},{r['auc_cv']:.4f},{r['duree_s']}\n")
    spark.stop()


if __name__ == "__main__":
    main()
