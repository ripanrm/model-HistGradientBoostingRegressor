"""
Freight rate prediction with machine learning.

Pipeline:
  1. Load train / validation / template / December chart inputs.
  2. Feature engineering (seasonality, lane geometry, log-distance).
  3. Time-based validation: train Jan-Sep, evaluate Oct.
     Compare Ridge regression vs HistGradientBoosting (rate-per-mile target).
  4. Retrain the winning model family as a 3-model ensemble on all
     clean Jan-Oct data.
  5. Predict validation.csv -> validation_predictions.csv
     Predict december-chart-inputs.csv -> december_chart_inputs.csv

Notes from EDA:
  - Negative weights are sign-flipped corruptions -> abs().
  - ~1.2% of posted rates are gross outliers (rate/mile outside 0.8-5)
    -> excluded from training, model uses absolute-error loss.
  - market_index / quote_signal HURT time-based holdout error
    (spurious / shifting signals) -> excluded. This also makes the
    December inputs (which lack them) directly predictable.
  - Validation contains 8 cities unseen in training -> mapped to
    "Unknown", coordinates still carry the geography.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = "data"

import time

def read_csv_retry(path, **kw):
    for attempt in range(30):
        try:
            return pd.read_csv(path, **kw)
        except FileNotFoundError:
            time.sleep(1)
    raise FileNotFoundError(path)

train_raw = read_csv_retry(f"{DATA}/train-test.csv", parse_dates=["date"])
valid_raw = read_csv_retry(f"{DATA}/validation.csv", parse_dates=["date"])
template = read_csv_retry(f"{DATA}/validation-predictions-template.csv")
dec_raw = read_csv_retry(f"{DATA}/december-chart-inputs.csv", parse_dates=["date"])

# December inputs have no coordinates: look them up from training cities
coords = {}
for _, r in train_raw.drop_duplicates("pickup").iterrows():
    coords[r.pickup] = (r.pickup_lat, r.pickup_lon)
for _, r in train_raw.drop_duplicates("delivery").iterrows():
    coords.setdefault(r.delivery, (r.delivery_lat, r.delivery_lon))
dec_raw["pickup_lat"], dec_raw["pickup_lon"] = zip(*dec_raw.pickup.map(coords))
dec_raw["delivery_lat"], dec_raw["delivery_lon"] = zip(*dec_raw.delivery.map(coords))

KNOWN_PICKUP, KNOWN_DELIVERY = set(train_raw.pickup), set(train_raw.delivery)


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["weight"] = d["weight"].abs()                      # fix sign-flip corruption
    doy = d["date"].dt.dayofyear
    d["dow"] = d["date"].dt.dayofweek
    for k in range(1, 5):                               # annual seasonality
        d[f"sin{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
        d[f"cos{k}"] = np.cos(2 * np.pi * k * doy / 365.25)
    d["logdist"] = np.log(d["distance"])
    d["latdiff"] = d["delivery_lat"] - d["pickup_lat"]
    d["londiff"] = d["delivery_lon"] - d["pickup_lon"]
    d["midlat"] = (d["delivery_lat"] + d["pickup_lat"]) / 2
    d["midlon"] = (d["delivery_lon"] + d["pickup_lon"]) / 2
    d["pickup"] = d["pickup"].where(d["pickup"].isin(KNOWN_PICKUP), "Unknown")
    d["delivery"] = d["delivery"].where(d["delivery"].isin(KNOWN_DELIVERY), "Unknown")
    for c in ["pickup", "delivery", "equipment"]:
        d[c] = d[c].astype("category")
    return d


FEATURES = ["pickup", "delivery", "equipment",
            "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
            "distance", "logdist", "weight", "dow",
            "sin1", "cos1", "sin2", "cos2", "sin3", "cos3", "sin4", "cos4",
            "latdiff", "londiff", "midlat", "midlon"]
CAT_IDX = [0, 1, 2]

train = make_features(train_raw)
valid = make_features(valid_raw)
dec = make_features(dec_raw)

clean = (train_raw["posted_rate"] / train_raw["distance"]).between(0.8, 5)
print(f"Training rows: {len(train)}  clean: {clean.sum()}  dropped outliers: {(~clean).sum()}")


def hgb(seed=0, iters=900, lr=0.03, leaves=63):
    return HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=iters, learning_rate=lr,
        max_leaf_nodes=leaves, min_samples_leaf=20,
        l2_regularization=0.1, categorical_features=CAT_IDX, random_state=seed)


def ridge():
    num = [c for c in FEATURES if c not in ("pickup", "delivery", "equipment")]
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["pickup", "delivery", "equipment"]),
    ])
    return make_pipeline(pre, Ridge(alpha=1.0))


# ---- 1. Time-based validation: train Jan-Sep, test Oct -------------------
hold_train = train[(train["date"] < "2025-10-01") & clean]
hold_test = train[train["date"] >= "2025-10-01"]
hold_clean = clean[train["date"] >= "2025-10-01"]
y_hold = hold_train["posted_rate"] / hold_train["distance"]   # rate per mile

print("\nOctober holdout (MAE on non-corrupted loads):")
for name, model in [("Ridge", ridge()), ("HistGradientBoosting", hgb())]:
    model.fit(hold_train[FEATURES], y_hold)
    pred = model.predict(hold_test[FEATURES]) * hold_test["distance"]
    mae = mean_absolute_error(hold_test.loc[hold_clean, "posted_rate"], pred[hold_clean])
    mape = np.mean(np.abs(pred[hold_clean] - hold_test.loc[hold_clean, "posted_rate"])
                   / hold_test.loc[hold_clean, "posted_rate"])
    print(f"  {name:22s} MAE=${mae:7.2f}  MAPE={mape:.2%}")

# ---- 2. Final model: 3x HGB ensemble on all clean data -------------------
full_train = train[clean]
y_full = full_train["posted_rate"] / full_train["distance"]

pred_valid = np.zeros(len(valid))
pred_dec = np.zeros(len(dec))
for seed, iters, lr, leaves in [(0, 900, 0.03, 63), (1, 700, 0.04, 63), (2, 900, 0.03, 31)]:
    model = hgb(seed, iters, lr, leaves)
    model.fit(full_train[FEATURES], y_full)
    pred_valid += model.predict(valid[FEATURES]) * valid["distance"].values / 3
    pred_dec += model.predict(dec[FEATURES]) * dec["distance"].values / 3
    print(f"Trained ensemble member seed={seed}")

# ---- 3. Write outputs -----------------------------------------------------
out = template.copy()
out["predicted_rate"] = out["load_id"].map(dict(zip(valid_raw["load_id"], pred_valid.round(2))))
assert out["predicted_rate"].notna().all() and len(out) == len(valid_raw)
out.to_csv(f"{DATA}/validation_predictions.csv", index=False)
print(f"\nvalidation_predictions.csv: {len(out)} rows, "
      f"mean=${out.predicted_rate.mean():.2f}, range ${out.predicted_rate.min():.2f}-${out.predicted_rate.max():.2f}")

dec_out = dec_raw.drop(columns=["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]).copy()
dec_out["date"] = dec_out["date"].dt.strftime("%Y-%m-%d")
dec_out["predicted_rate"] = pred_dec.round(2)
dec_out.to_csv(f"{DATA}/december_chart_inputs.csv", index=False)
print(f"december_chart_inputs.csv: {len(dec_out)} rows, "
      f"range ${dec_out.predicted_rate.min():.2f}-${dec_out.predicted_rate.max():.2f}")
print(dec_out.to_string(index=False))
