import atexit
from functools import cache

import joblib
import pyperf
from pyspark.ml import PipelineModel
from threadpoolctl import threadpool_limits

import train


@cache
def spark_inputs():
    spark = train.spark_session()
    atexit.register(spark.stop)
    training, test = train.spark_data(spark)
    training.cache().count()
    test.cache().count()
    return train.spark_pipeline(), training, PipelineModel.load(train.SPARK_MODEL), test


@cache
def local_inputs():
    x, y, test, _ = train.local_data()
    return train.local_pipeline(len(x)), x, y, joblib.load(train.LOCAL_MODEL), test


if __name__ == "__main__":
    runner = pyperf.Runner(processes=1, warmups=1, values=3, loops=1)
    runner.argparser.set_defaults(copy_env=True)
    spark_setup = "pipeline, training, model, test = spark_inputs()"
    runner.timeit("Spark fit", "pipeline.fit(training)", setup=spark_setup, globals=globals())
    runner.timeit("Spark predict", "train.spark_predict(model, test)", setup=spark_setup, globals=globals())

    local_setup = "pipeline, x, y, model, test = local_inputs()"
    with threadpool_limits(4):
        runner.timeit("sklearn fit", "pipeline.fit(x, y)", setup=local_setup, globals=globals())
        runner.timeit("sklearn predict", "model.predict_proba(test)[:, 1]", setup=local_setup, globals=globals())
