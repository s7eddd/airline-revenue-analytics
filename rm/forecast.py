"""Pickup forecast of final passengers per flight.

A pickup model is one of the classic revenue management forecasts:
  final passengers = passengers already booked at a checkpoint
                     + average pickup from that checkpoint to departure
The average pickup is learned from past flights on the same route and
weekday. It is simple, easy to explain, and a common baseline before
moving to machine learning models.
"""

import numpy as np
import pandas as pd

CHECKPOINTS = [60, 30, 14, 7]


def bookings_on_hand(bookings, flights, checkpoints=CHECKPOINTS):
    """Passengers booked at each checkpoint (days before departure) and at departure."""
    dep = flights.set_index("flight_id")["departure_date"]
    b = bookings.assign(dbd=(bookings["flight_id"].map(dep) - bookings["booking_date"]).dt.days)
    out = flights[["flight_id", "route", "departure_date"]].copy()
    out["weekday"] = out["departure_date"].dt.weekday
    for c in checkpoints:
        s = b[b["dbd"] >= c].groupby("flight_id")["pax"].sum()
        out[f"bk_{c}"] = out["flight_id"].map(s).fillna(0)
    out["final"] = out["flight_id"].map(b.groupby("flight_id")["pax"].sum()).fillna(0)
    return out


def fit(train, checkpoints=CHECKPOINTS):
    """Average pickup per route, weekday and checkpoint."""
    model = {}
    for c in checkpoints:
        pickup = (train["final"] - train[f"bk_{c}"]).groupby([train["route"], train["weekday"]]).mean()
        model[c] = pickup
    return model


def predict(model, df, checkpoint):
    key = pd.MultiIndex.from_arrays([df["route"], df["weekday"]])
    pickup = model[checkpoint].reindex(key).to_numpy()
    return df[f"bk_{checkpoint}"].to_numpy() + np.nan_to_num(pickup)


def mape(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    mask = actual > 0
    return float(np.mean(np.abs(actual[mask] - predicted[mask]) / actual[mask]))


def evaluate(onhand, split_date="2026-05-01", checkpoints=CHECKPOINTS):
    """Train on flights before split_date, test on flights after it."""
    train = onhand[onhand["departure_date"] < split_date]
    test = onhand[onhand["departure_date"] >= split_date].copy()
    model = fit(train, checkpoints)
    rows = []
    for c in checkpoints:
        test[f"fc_{c}"] = predict(model, test, c)
        naive = test[f"bk_{c}"] * (train["final"].sum() / train[f"bk_{c}"].sum())
        rows.append({
            "days_before_departure": c,
            "pickup_mape": mape(test["final"], test[f"fc_{c}"]),
            "naive_ratio_mape": mape(test["final"], naive),
        })
    return pd.DataFrame(rows), test
