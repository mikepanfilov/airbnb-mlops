import argparse
import json
import os
import pickle
from pathlib import Path

import boto3
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORY_COLUMNS = ["neighbourhood_cleansed", "property_type", "room_type"]
DROP_COLUMNS = ["listing_id", "snapshot_date", "price"]


def read_s3_csv():
    client = boto3.client(
        "s3",
        endpoint_url=os.environ["S3_ENDPOINT_URL"],
        region_name=os.getenv("AWS_DEFAULT_REGION", "ru-central1"),
    )
    response = client.get_object(Bucket=os.environ["S3_BUCKET"], Key=os.environ["S3_KEY"])
    return pd.read_csv(response["Body"], dtype={"listing_id": str})


def build_pipeline(numeric_columns, n_neighbors=5):
    numeric_pipeline = Pipeline([
        ("fill", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ("fill", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    preprocessor = ColumnTransformer([
        ("numbers", numeric_pipeline, numeric_columns),
        ("category", categorical_pipeline, CATEGORY_COLUMNS)
    ], remainder="drop")
    return Pipeline([("prepare", preprocessor), ("model", KNeighborsRegressor(n_neighbors=n_neighbors))])

def metric_row(model, features, answers):
    pred = model.predict(features)
    return {"mae": round(mean_absolute_error(answers, pred), 2),
            "rmse": round(root_mean_squared_error(answers, pred), 2),
            "r2": round(r2_score(answers, pred), 3)}


def main():
    parser = argparse.ArgumentParser(description="обучаем модель цены airbnb на данных из S3")
    parser.add_argument("--output-dir", default="/artifacts")
    args = parser.parse_args()

    data = read_s3_csv().drop_duplicates()
    dates = sorted(data["snapshot_date"].unique())
    train = data[data["snapshot_date"] == dates[0]]
    val = data[data["snapshot_date"] == dates[1]]
    test = data[data["snapshot_date"] == dates[2]]
    X_train, y_train = train.drop(columns=DROP_COLUMNS), train["price"]
    X_val, y_val = val.drop(columns=DROP_COLUMNS), val["price"]
    X_test, y_test = test.drop(columns=DROP_COLUMNS), test["price"]

    numeric_columns = [column for column in X_train.columns if column not in CATEGORY_COLUMNS]
    pipeline = build_pipeline(numeric_columns)
    pipeline.fit(X_train, y_train)

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "model.pkl").open("wb") as file:
        pickle.dump(pipeline, file)

    report = {
        "validation": metric_row(pipeline, X_val, y_val),
        "test": metric_row(pipeline, X_test, y_test),
        "rows": {"train": len(X_train), "validation": len(X_val), "test": len(X_test)},
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    print(f"модель сохранена по адресу: {output / 'model.pkl'}")


if __name__ == "__main__":
    main()