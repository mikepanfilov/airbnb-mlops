from pathlib import Path

from dotenv import load_dotenv

from train.train import CATEGORY_COLUMNS, DROP_COLUMNS, build_pipeline, read_s3_csv, split_by_snapshot

load_dotenv()
train, base, new = split_by_snapshot(read_s3_csv())

X_train = train.drop(columns=DROP_COLUMNS)
numeric_columns = [column for column in X_train.columns if column not in CATEGORY_COLUMNS]
pipeline = build_pipeline(numeric_columns).fit(X_train, train["price"])

output = Path("predictions")
output.mkdir(exist_ok=True)
columns = ["listing_id", "snapshot_date", "neighbourhood_cleansed", "room_type", "accommodates"]
for name, part in [("base", base), ("new", new)]:
    result = part[columns].copy()
    result["prediction"] = pipeline.predict(part.drop(columns=DROP_COLUMNS)).round(2)
    result.to_csv(output / f"{name}.csv", index=False)
    print(name, result.shape)
