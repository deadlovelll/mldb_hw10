from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pyspark import ml
from pyspark.ml import feature as sf
from pyspark.ml.classification import LogisticRegression as SparkLogisticRegression
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession, functions as F
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "covertype.parquet"
NUM = ["elevation", "slope", "water_horizontal", "water_vertical", "road",
       "shade_9", "shade_12", "shade_15", "fire"]
CAT = ["area", "soil"]
FEATURES = NUM + ["aspect"] + CAT
REG = 0.001
SPARK_MODEL = str(ROOT / "spark_model")
LOCAL_MODEL = ROOT / "sklearn.joblib"


def spark_pipeline():
    return ml.Pipeline(stages=[
        sf.SQLTransformer(statement="SELECT *, sin(radians(aspect)) AS east, "
                                    "cos(radians(aspect)) AS north FROM __THIS__"),
        sf.VectorAssembler(inputCols=NUM, outputCol="numeric"),
        sf.StandardScaler(inputCol="numeric", outputCol="scaled", withMean=True),
        sf.StringIndexer(inputCols=CAT, outputCols=["area_id", "soil_id"],
                         stringOrderType="alphabetAsc", handleInvalid="keep"),
        sf.OneHotEncoder(inputCols=["area_id", "soil_id"], outputCols=["area_vec", "soil_vec"]),
        sf.VectorAssembler(inputCols=["scaled", "east", "north", "area_vec", "soil_vec"],
                           outputCol="features"),
        SparkLogisticRegression(regParam=REG, standardization=False, maxIter=500, tol=1e-6),
    ])


def local_pipeline(n):
    direction = make_pipeline(
        FunctionTransformer(np.deg2rad),
        make_union(FunctionTransformer(np.sin), FunctionTransformer(np.cos)),
    )
    features = make_column_transformer(
        (StandardScaler(), NUM),
        (direction, ["aspect"]),
        (OneHotEncoder(handle_unknown="ignore"), CAT),
    )
    return make_pipeline(features, LogisticRegression(C=1 / (n * REG), max_iter=500, tol=1e-6))


def spark_session():
    return SparkSession.builder.appName("Covertype").getOrCreate()


def spark_data(spark):
    df = spark.read.parquet(str(DATA))
    label = (F.col("cover_type") == 1).cast("double").alias("label")
    train = df.filter(~F.col("test")).select(*FEATURES, label).repartition(8)
    test = df.filter(F.col("test")).select("id", *FEATURES).repartition(8)
    return train, test


def local_data():
    df = pd.read_parquet(DATA).set_index("id").sort_index()
    x, y = df[FEATURES], df.cover_type == 1
    return x[~df.test], y[~df.test], x[df.test], y[df.test]


def spark_predict(model, test):
    scores = model.transform(test).select("id", vector_to_array("probability")[1].alias("p"))
    return scores.toPandas().set_index("id")["p"].sort_index()


def main():
    x_train, y_train, x_test, y_test = local_data()
    with spark_session() as spark:
        train, test = spark_data(spark)
        model = spark_pipeline().fit(train)
        model.write().overwrite().save(SPARK_MODEL)
        p = spark_predict(model, test).loc[y_test.index]

    with threadpool_limits(4):
        local = local_pipeline(len(x_train)).fit(x_train, y_train)
        joblib.dump(local, LOCAL_MODEL)
        q = local.predict_proba(x_test)[:, 1]

    metrics = pd.DataFrame([
        dict(model=name, roc_auc=roc_auc_score(y_test, scores),
             accuracy=accuracy_score(y_test, scores > 0.5))
        for name, scores in [("Spark", p), ("sklearn", q)]
    ])
    metrics.to_csv(ROOT / "results.csv", index=False)
    print(metrics)
    print("Разных ответов:", np.count_nonzero((p > 0.5) != (q > 0.5)))


if __name__ == "__main__":
    main()
