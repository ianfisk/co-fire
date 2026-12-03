import numpy as np
import pandas as pd
import torch

from constants import CE_LOSS_IGNORE_INDEX

def evaluate_metrics(model, data, index_fuel, select=None):
    from pyspark.sql import SparkSession
    from pyspark.ml.classification import RandomForestClassificationModel
    from pyspark.ml.linalg import Vectors

    num_classes = len(index_fuel)
    counts = np.zeros((num_classes, num_classes), dtype=np.int64)
    is_rand_forest = isinstance(model, RandomForestClassificationModel)

    if is_rand_forest:
        spark = SparkSession.builder.getOrCreate()
        if model.numClasses != num_classes:
            raise ValueError("Model output does not match fuel-class mapping.")
    else:
        device = next(model.parameters()).device
        model.eval()

    with torch.no_grad():
        for features, labels in data:
            labels = labels.cpu()
            valid = labels != CE_LOSS_IGNORE_INDEX
            
            if select is not None:
                valid = valid & select(labels)

            if is_rand_forest:
                x = features.cpu().permute(0, 2, 3, 1)[valid].numpy()
                y = labels[valid].numpy()
                if not len(y):
                    continue
                records = [(float(label), Vectors.dense(row)) for label, row in zip(y, x)]
                df = spark.createDataFrame(spark.sparkContext.parallelize(records, 16), ["label", "features"])
                grouped = (model.transform(df)
                           .groupBy("label", "prediction")
                           .count()
                           .collect())
                for row in grouped:
                    counts[int(row.label), int(row.prediction)] += row["count"]
            else:
                scores= model(features.to(device))
                if scores.shape[1] != num_classes:
                    raise ValueError("Model output does not match fuel-class mapping.")

                predictions = scores.argmax(dim=1).cpu()

                actual = labels[valid].numpy()
                predicted = predictions[valid].numpy()

                pairs = actual * num_classes + predicted
                batch = np.bincount(pairs, minlength=num_classes ** 2)
                counts += batch.reshape(num_classes, num_classes)

    support = counts.sum(axis=1)
    predicted_count = counts.sum(axis=0)
    correct = counts.diagonal()
    total_pixels = support.sum()

    if total_pixels == 0:
        raise ValueError("No valid pixels were available")

    precision = correct / np.maximum(predicted_count, 1)
    recall = correct / np.maximum(support, 1)
    f1 = 2 * correct / np.maximum(support + predicted_count, 1)

    present = support > 0
    weights = support / total_pixels

    summary = {
        "pixels": int(total_pixels),
        "accuracy": correct.sum() / total_pixels,
        "weighted_precision": np.sum(precision * weights),
        "weighted_recall": np.sum(recall * weights),
        "weighted_f1": np.sum(f1 * weights),
        "macro_f1": f1[present].mean(),
    }

    fuel_codes = [index_fuel[i] for i in range(num_classes)]
    per_class = pd.DataFrame(
        {
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        },
        index = pd.Index(fuel_codes, name="fuel_code")
    )

    confusion = pd.DataFrame(
        counts,
        index = pd.Index(fuel_codes, name = "actual_code"),
        columns = pd.Index(fuel_codes, name="predicted_code"),
    )

    return summary, per_class.loc[present], confusion