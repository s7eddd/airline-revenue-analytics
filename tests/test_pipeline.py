import pandas as pd
import pytest

from rm import forecast, kpis, pipeline, quality


def small_data():
    flights = pd.DataFrame({
        "flight_id": ["F1", "F2"],
        "route": ["DOH-LHR", "DOH-LHR"],
        "departure_date": pd.to_datetime(["2026-03-10", "2026-03-11"]),
        "distance_km": [5000, 5000],
        "seats": [10, 10],
    })
    bookings = pd.DataFrame({
        "booking_id": ["B1", "B2", "B3", "B3", "B4", "B5", "B6"],
        "flight_id": ["F1", "F1", "F2", "F2", "F2", "F1", "F9"],
        "booking_date": pd.to_datetime(["2026-03-01", "2026-02-01", "2026-03-05", "2026-03-05",
                                        "2026-04-01", "2026-03-02", "2026-03-01"]),
        "fare_class": ["Y", "K", "J", "J", "M", None, "Y"],
        "pax": [2, 3, 1, 1, 1, 1, 1],
        "fare_per_pax": [1000.0, 500.0, 4000.0, 4000.0, 800.0, 900.0, -5.0],
    })
    return flights, bookings


def test_quality_checks_catch_each_problem():
    flights, bookings = small_data()
    issues = quality.find_issues(bookings, flights)
    assert issues["duplicate_booking_id"].sum() == 1
    assert issues["booked_after_departure"].sum() == 1
    assert issues["missing_or_invalid_fare_class"].sum() == 1
    assert issues["zero_or_negative_fare"].sum() == 1
    assert issues["unknown_flight"].sum() == 1


def test_clean_keeps_only_valid_rows():
    flights, bookings = small_data()
    clean, report = quality.clean(bookings, flights)
    assert list(clean["booking_id"]) == ["B1", "B2", "B3"]
    assert report.set_index("check").loc["total_rows_removed", "rows_failed"] == 4


def test_schema_check_raises_on_missing_column():
    flights, bookings = small_data()
    with pytest.raises(ValueError):
        quality.check_schema(bookings.drop(columns=["pax"]))


def test_kpi_formulas():
    flights, bookings = small_data()
    clean, _ = quality.clean(bookings, flights)
    f = kpis.flight_level(clean, flights)
    f["all"] = "x"
    t = kpis.summarise(f, "all").iloc[0]
    # F1: 5 pax, 3500 QAR; F2: 1 pax, 4000 QAR; 20 seats, 5000 km
    assert t["pax"] == 6
    assert t["revenue"] == pytest.approx(7500)
    assert t["load_factor"] == pytest.approx(0.3)
    assert t["rask"] == pytest.approx(7500 / (20 * 5000))
    assert t["yield"] == pytest.approx(7500 / (6 * 5000))


def test_revenue_counts_only_flown_passengers():
    flights, bookings = small_data()
    flights["seats"] = [4, 10]  # F1 has 5 booked but only 4 seats
    clean, _ = quality.clean(bookings, flights)
    f = kpis.flight_level(clean, flights).set_index("flight_id")
    assert f.loc["F1", "pax_flown"] == 4
    assert f.loc["F1", "oversold"] == 1
    assert f.loc["F1", "revenue"] == pytest.approx(3500 * 4 / 5)


def test_pickup_forecast_is_exact_when_pickup_is_constant():
    df = pd.DataFrame({
        "route": ["A"] * 4, "weekday": [0] * 4,
        "departure_date": pd.to_datetime(["2026-01-05", "2026-01-12", "2026-05-04", "2026-05-11"]),
        "bk_7": [80, 90, 85, 70], "final": [100, 110, 105, 90],
    })
    acc, test = forecast.evaluate(df, checkpoints=[7])
    assert acc.loc[0, "pickup_mape"] == pytest.approx(0)
    assert list(test["fc_7"]) == [105, 90]


def test_full_pipeline_runs(tmp_path):
    r = pipeline.run(out_dir=tmp_path)
    assert (tmp_path / "dashboard.html").exists()
    assert r["rows_clean"] < r["rows_in"]
    assert 0.5 < r["totals"]["load_factor"] < 1.0
    acc = r["accuracy"]
    # the pickup model should beat the simple baseline at every checkpoint
    assert (acc["pickup_mape"] < acc["naive_ratio_mape"]).all()
