import argparse
import os
import io
import sys

import numpy as np
import rasterio
from rasterio.windows import Window
from pyspark.sql import SparkSession
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.linalg import Vectors
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator

from constants import SEED, DEFAULT_TILE_SIZE
from split_data import PATTERN

HDFS = "hdfs://sacramento.cs.colostate.edu:30141"
EMBEDDINGS = HDFS + "/final/data/2022_foco_bbox_full_cog.tif"
TARGETS = HDFS + "/final/data/surface_fuels_aligned.tif"
OUTPUT = HDFS + "/final/models/random_forest_model"

def open_hdfs(spark, path, mode="rb"):
    jvm = spark.sparkContext._jvm
    conf = spark.sparkContext._jsc.hadoopConfiguration()
    jpath = jvm.org.apache.hadoop.fs.Path(str(path))
    fs = jpath.getFileSystem(conf)

    class HDFSReader(io.RawIOBase):
        def __init__(self):
            super().__init__()
            self.length = int(fs.getFileStatus(jpath).getLen())
            self.stream = fs.open(jpath)

        def readable(self):
            return True

        def seekable(self):
            return True

        def tell(self):
            return self.stream.getPos()

        def seek(self, offset, whence=0):
            position = (0, self.tell(), self.length)[whence] + offset
            self.stream.seek(position)
            return position

        def readinto(self, buffer):
            size = min(len(buffer), self.length - self.tell())
            if size <= 0:
                return 0
            data = jvm.org.apache.commons.io.IOUtils.toByteArray(self.stream, size)
            buffer[:size] = bytes(data)
            return size

        def close(self):
            if not self.closed:
                self.stream.close()
            super().close()

    return io.BufferedReader(HDFSReader())

def open_rasterio(spark, path):
    if path.startswith("hdfs://"):
        return rasterio.open(path.rsplit("/", 1)[-1], opener= lambda _path, mode="rb": open_hdfs(spark, path, mode))
    return rasterio.open(path)

def load_pixels(spark, embeddings, target, pixels_per_tile):
    rng = np.random.default_rng(SEED)
    records = []
    size = DEFAULT_TILE_SIZE

    with open_rasterio(spark, target) as src:
        labels = src.read(1)
        classes = np.unique(labels)
        transform, crs = src.transform, src.crs

    with open_rasterio(spark, embeddings) as src:
        if (src.height, src.width) != labels.shape or src.transform != transform or src.crs != crs:
            raise ValueError("Embeddings and target rasters are not aligned or have different dimensions.")

        for row in range(src.height // size):
            for col in range(src.width // size):
                split = int(PATTERN[row % PATTERN.shape[0]][col % PATTERN.shape[1]])
                if split == 3:
                    continue  # Skip test tiles

                r, c = row * size, col * size
                x = src.read(window=Window(c, r, size, size))
                x = x.reshape(src.count, -1).T
                y = labels[r:r + size, c:c + size].ravel()
                valid = np.flatnonzero(np.isfinite(x).all(axis=1))
                chosen = rng.choice(valid, min(pixels_per_tile, len(valid)), replace=False)
                for i in chosen:
                    records.append((split, float(np.searchsorted(classes, y[i])), Vectors.dense(x[i])))
    data = spark.createDataFrame(spark.sparkContext.parallelize(records, 32), ["split", "label", "features"])
    data = data.withColumn("label", data["label"].alias("label", metadata={"ml_attr": {"type": "nominal", "num_values": len(classes)}}))

    return data, classes

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a Random Forest model on surface-fuel data.")
    parser.add_argument("--embeddings", nargs="?", default=EMBEDDINGS)
    parser.add_argument("--target", nargs="?", default=TARGETS)
    parser.add_argument("-o", "--output", nargs="?", default=OUTPUT)
    parser.add_argument("--pixels_per_tile", nargs="?", default=32)
    parser.add_argument("--master", default="spark://salt-lake-city.cs.colostate.edu:30216")
    parser.add_argument("--tune", action="store_true", help="Whether to perform hyperparameter tuning.")
    args = parser.parse_args()

    if args.pixels_per_tile < 1:
        raise ValueError("pixels_per_tile must be a positive integer.")
    os.environ["PYSPARK_PYTHON"] = sys.executable

    spark = (SparkSession.builder.master(args.master)
                .appName("Random Forest Model Training")
                .config("spark.cores.max", "2")
                .config("spark.executor.memory", "2g")
                .config("spark.pyspark.python", sys.executable)
                .getOrCreate())
    try:
        data, classes = load_pixels(spark, args.embeddings, args.target, args.pixels_per_tile)
        train = data.filter("split = 1").select("label", "features").cache()
        validation = data.filter("split = 2").select("label", "features").cache()
        print("cached rows:", train.count(), validation.count())

        accuracy = MulticlassClassificationEvaluator(metricName="accuracy")
        weighted_f1 = MulticlassClassificationEvaluator(metricName="f1")

        forest = RandomForestClassifier(
            labelCol="label", featuresCol="features",
            numTrees=20, maxDepth=25,
            featureSubsetStrategy="sqrt", minInstancesPerNode=5,
            maxBins=32, seed=SEED
        )

        model = forest.fit(train)
        predictions = model.transform(validation).select("label", "prediction").cache()
        print("accuracy:", round(accuracy.evaluate(predictions), 4))
        print("weighted f1:", round(weighted_f1.evaluate(predictions), 4))
        predictions.unpersist()

        final_model = model
        if args.tune:
            grid = (ParamGridBuilder()
                    .addGrid(forest.numTrees, [1, 5, 10, 20, 50, 100])
                    .addGrid(forest.maxDepth, [5, 10, 25])
                    .addGrid(forest.minInstancesPerNode, [1, 5])
                    .build())

            results = []
            for params in grid:
                fitted = forest.fit(train, params)
                scored = fitted.transform(validation).select("label", "prediction").cache()

                result = {
                    "numTrees": params[forest.numTrees],
                    "maxDepth": params[forest.maxDepth],
                    "minInstancesPerNode": params[forest.minInstancesPerNode],
                    "accuracy": accuracy.evaluate(scored),
                    "weighted_f1": weighted_f1.evaluate(scored)
                }
                results.append(result)
                scored.unpersist()
                print(result, flush=True)

            print("Completed configurations:", len(results))
            for r in sorted(results, key=lambda r: (r["numTrees"], r["maxDepth"], r["minInstancesPerNode"])):
                print("trees %3d depth %2s minNode %d accuracy %.4f f1 %.4f" % (r["numTrees"], r["maxDepth"], r["minInstancesPerNode"], r["accuracy"], r["weighted_f1"]))

            best = min(results, key=lambda r: (-round(r["weighted_f1"], 4), r["maxDepth"], r["numTrees"], -r["minInstancesPerNode"]))
            print("Best configuration:", best)

            final_forest = RandomForestClassifier(
                labelCol="label", featuresCol="features",
                numTrees=best["numTrees"], maxDepth=best["maxDepth"],
                minInstancesPerNode=best["minInstancesPerNode"],
                featureSubsetStrategy="sqrt", maxBins=32, seed=SEED
            )
            final_model = final_forest.fit(train)

        final_model.write().overwrite().save(args.output)
        print("Model saved to:", args.output)
        print("Label mapping:", dict(enumerate(classes.tolist())))
        train.unpersist()
        validation.unpersist()
    finally:
        spark.stop()