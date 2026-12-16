import numpy as np
import pandas as pd
import pytest

from train.train import CATEGORY_COLUMNS, DROP_COLUMNS, build_pipeline


@pytest.fixture
def listings():
    # 3 даты и 4 тестовых объявления на каждую
    rows = []
    for date in ["2026-03-21", "2026-06-19", "2026-09-17"]:
        rows += [
            ["007", date, 51.50, -0.12, 2, 1.0, 1.0, 1.0, 2.0, "Westminster", "Entire rental unit", "Entire home/apt", 150.0],
            ["101", date, 51.46, -0.17, 1, 1.0, np.nan, 1.0, 1.0, "Wandsworth", "Private room in home", "Private room", 60.0],
            ["202", date, 51.54, -0.07, 4, 2.0, 2.0, np.nan, 3.0, "Hackney", "Entire home", "Entire home/apt", 220.0],
            ["303", date, 51.52, -0.06, 3, np.nan, 1.0, 2.0, np.nan, "Tower Hamlets", "Entire rental unit", "Entire home/apt", 130.0],
        ]
    rows.append(rows[0])
    columns = ["listing_id", "snapshot_date", "latitude", "longitude", "accommodates",
               "bathrooms", "bedrooms", "beds", "minimum_nights",
               "neighbourhood_cleansed", "property_type", "room_type", "price"]
    return pd.DataFrame(rows, columns=columns)


@pytest.fixture
def features(listings):
    return listings.drop(columns=DROP_COLUMNS)


@pytest.fixture
def fitted_pipeline(listings, features):
    numeric_columns = [column for column in features.columns if column not in CATEGORY_COLUMNS]
    # 13 строк в наборе поэтому меньше соседей
    return build_pipeline(numeric_columns, n_neighbors=2).fit(features, listings["price"])