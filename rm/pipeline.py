"""End to end pipeline: load, check quality, compute KPIs, forecast, publish."""

from pathlib import Path

import pandas as pd

from rm import dashboard, forecast, kpis, quality

ROOT = Path(__file__).resolve().parent.parent


def load(data_dir):
    flights = pd.read_csv(data_dir / "flights.csv", parse_dates=["departure_date"])
    bookings = pd.read_csv(data_dir / "bookings.csv.gz", parse_dates=["booking_date"])
    return flights, bookings


def run(data_dir=ROOT / "data", out_dir=ROOT / "output"):
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True)
    flights, raw = load(Path(data_dir))

    bookings, qreport = quality.clean(raw, flights)

    f = kpis.flight_level(bookings, flights)
    f["month"] = f["departure_date"].dt.to_period("M")
    f["all"] = "network"
    totals = kpis.summarise(f, "all").iloc[0].copy()
    totals["oversold_flights"] = int((f["oversold"] > 0).sum())
    by_route = kpis.summarise(f, "route")
    by_route_month = kpis.summarise(f, ["route", "month"])
    mix = kpis.fare_class_mix(bookings)
    curve = kpis.booking_curve(bookings, flights)
    over = kpis.oversold_by_route(f)

    onhand = forecast.bookings_on_hand(bookings, flights)
    acc, test = forecast.evaluate(onhand)

    qreport.to_csv(out_dir / "data_quality_report.csv", index=False)
    by_route.to_csv(out_dir / "kpis_by_route.csv", index=False)
    by_route_month.to_csv(out_dir / "kpis_by_route_month.csv", index=False)
    acc.to_csv(out_dir / "forecast_accuracy.csv", index=False)
    html = dashboard.build(totals, by_route, by_route_month, mix, curve, acc, qreport, over)
    (out_dir / "dashboard.html").write_text(html, encoding="utf-8")

    return {"totals": totals, "by_route": by_route, "accuracy": acc, "quality": qreport,
            "rows_in": len(raw), "rows_clean": len(bookings)}


def main():
    r = run()
    t = r["totals"]
    print(f"Rows in: {r['rows_in']:,}   clean: {r['rows_clean']:,}")
    print(r["quality"].to_string(index=False))
    print(f"\nRevenue QAR {t['revenue']:,.0f} | pax {t['pax']:,.0f} | LF {t['load_factor']:.1%} | "
          f"RASK {t['rask']:.3f} | yield {t['yield']:.3f}")
    print("\n" + r["by_route"][["route", "load_factor", "revenue", "rask", "yield"]].to_string(index=False))
    print("\n" + r["accuracy"].to_string(index=False))
    print("\nDashboard written to output/dashboard.html")


if __name__ == "__main__":
    main()
