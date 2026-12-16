import io

import train.train as train_module
from train.train import split_by_snapshot


class FakeS3:
    def __init__(self, csv_text):
        self.csv_text = csv_text
        self.calls = []

    def get_object(self, Bucket, Key):
        self.calls.append((Bucket, Key))
        return {"Body": io.BytesIO(self.csv_text.encode())}


def test_read_s3_csv_without_real_s3(listings, monkeypatch):
    fake = FakeS3(listings.to_csv(index=False))
    monkeypatch.setattr(train_module.boto3, "client", lambda *args, **kwargs: fake)
    monkeypatch.setenv("S3_ENDPOINT_URL", "https://example.test")
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "prepared/listings.csv")

    result = train_module.read_s3_csv()

    assert fake.calls == [("test-bucket", "prepared/listings.csv")]
    assert result.shape == listings.shape
    assert list(result.columns) == list(listings.columns)
    assert result["listing_id"].iloc[0] == "007"


def test_split_by_snapshot(listings):
    train, val, test = split_by_snapshot(listings)

    assert (len(train), len(val), len(test)) == (4, 4, 4)
    assert train["snapshot_date"].unique().tolist() == ["2026-03-21"]
    assert val["snapshot_date"].unique().tolist() == ["2026-06-19"]
    assert test["snapshot_date"].unique().tolist() == ["2026-09-17"]