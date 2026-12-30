"""Data quality checks for booking data.

Each check finds rows that would give wrong numbers if they reached a
revenue report. The pipeline logs how many rows each check caught and
then removes them, so every KPI downstream is built on clean data.
"""

import pandas as pd

REQUIRED_COLUMNS = ["booking_id", "flight_id", "booking_date", "fare_class", "pax", "fare_per_pax"]
VALID_CLASSES = {"J", "Y", "B", "M", "K"}


def check_schema(bookings):
    missing = [c for c in REQUIRED_COLUMNS if c not in bookings.columns]
    if missing:
        raise ValueError(f"bookings file is missing columns: {missing}")


def find_issues(bookings, flights):
    """Return a dict of check name -> boolean mask of failing rows."""
    check_schema(bookings)
    dep = bookings["flight_id"].map(flights.set_index("flight_id")["departure_date"])
    return {
        "duplicate_booking_id": bookings.duplicated("booking_id", keep="first"),
        "unknown_flight": dep.isna(),
        "missing_or_invalid_fare_class": ~bookings["fare_class"].isin(VALID_CLASSES),
        "zero_or_negative_fare": bookings["fare_per_pax"] <= 0,
        "invalid_pax_count": ~bookings["pax"].between(1, 9),
        "booked_after_departure": bookings["booking_date"] > dep,
    }


def clean(bookings, flights):
    """Remove failing rows. Returns (clean bookings, quality report)."""
    issues = find_issues(bookings, flights)
    bad = pd.Series(False, index=bookings.index)
    rows = []
    for name, mask in issues.items():
        rows.append({"check": name, "rows_failed": int(mask.sum())})
        bad |= mask
    report = pd.DataFrame(rows)
    report.loc[len(report)] = {"check": "total_rows_removed", "rows_failed": int(bad.sum())}
    report["share_of_rows"] = (report["rows_failed"] / len(bookings)).round(5)
    return bookings[~bad].reset_index(drop=True), report
