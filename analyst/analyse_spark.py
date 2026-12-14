# -*- coding: utf-8 -*-
"""
PhishGuard - Analyse descriptive avec Spark SQL

Calcule, pour chacune des 30 variables, le taux de phishing selon sa valeur
(-1 suspect, 0 douteux, 1 normal), en Spark SQL. Même résultat que la version
pandas (analyse_phishing.py), mais calculé de façon distribuée.

Lancer : python analyst/analyse_spark.py
Sortie : analyst/figures/taux_phishing_spark.csv
"""

import os
from pyspark.sql import SparkSession

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.abspath(os.path.join(ICI, ".."))


def main():
    spark = (SparkSession.builder.appName("PhishGuard-analyse").master("local[*]")
             .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")

    df = spark.read.csv(os.path.join(RACINE, "data", "phishing_uci.csv"),
                        header=True, inferSchema=True)
    df.createOrReplaceTempView("sites")
    variables = [c for c in df.columns if c != "Result"]

    print(spark.sql("""
        SELECT CASE WHEN Result = -1 THEN 'phishing' ELSE 'légitime' END AS classe,
               COUNT(*) AS nb, ROUND(100 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS pct
        FROM sites GROUP BY Result
    """).toPandas().to_string(index=False))

    requete = " UNION ALL ".join(
        f"""SELECT '{v}' AS variable, {v} AS valeur, COUNT(*) AS nb,
                   ROUND(100 * AVG(CASE WHEN Result = -1 THEN 1 ELSE 0 END), 1) AS pct_phishing
            FROM sites GROUP BY {v}""" for v in variables)
    taux = spark.sql(requete).toPandas()

    ecart = (taux.groupby("variable")["pct_phishing"].agg(lambda s: s.max() - s.min())
                 .sort_values(ascending=False).rename("ecart_points"))
    print("\nVariables les plus révélatrices (écart du taux de phishing) :")
    print(ecart.head(10).to_string())

    os.makedirs(os.path.join(ICI, "figures"), exist_ok=True)
    taux.sort_values(["variable", "valeur"]).to_csv(
        os.path.join(ICI, "figures", "taux_phishing_spark.csv"), index=False)
    spark.stop()


if __name__ == "__main__":
    main()
