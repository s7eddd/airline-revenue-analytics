"""Generate a synthetic airline booking dataset.

The data is made up, but it follows the patterns a revenue management
team works with: bookings build up over a 120 day booking window,
cheaper fare classes sell early, expensive ones sell late, and demand
changes by route, weekday and month.

A small number of data quality problems are injected on purpose so the
pipeline has something real to catch.
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
OUT_DIR = Path(__file__).resolve().parent

# route: (distance km, base demand per flight, seats)
ROUTES = {
    "DOH-LHR": (5240, 300, 354),
    "DOH-JFK": (10790, 290, 354),
    "DOH-CDG": (4980, 270, 335),
    "DOH-BOM": (1960, 300, 310),
    "DOH-SIN": (6290, 255, 335),
    "DOH-DXB": (380, 240, 278),
}

# fare class: (share of route base fare, typical booking window in days)
FARE_CLASSES = {
    "J": (4.2, 25),   # business
    "Y": (1.6, 10),   # full economy
    "B": (1.15, 20),
    "M": (0.85, 40),
    "K": (0.6, 70),   # deepest discount, sells earliest
}

MONTH_FACTOR = {1: 0.95, 2: 0.88, 3: 0.97, 4: 1.0, 5: 1.02, 6: 1.12}
WEEKDAY_FACTOR = [0.95, 0.92, 0.94, 1.0, 1.08, 1.06, 1.02]  # Mon to Sun


def base_fare(distance_km):
    """Average economy fare in QAR for a route, roughly by distance."""
    return 350 + 0.42 * distance_km


def make_flights():
    dates = pd.date_range("2026-01-01", "2026-06-30", freq="D")
    rows = []
    for route, (dist, _, seats) in ROUTES.items():
        for d in dates:
            rows.append({
                "flight_id": f"QR-{route}-{d:%Y%m%d}",
                "route": route,
                "departure_date": d,
                "distance_km": dist,
                "seats": seats,
            })
    return pd.DataFrame(rows)


def make_bookings(flights, rng):
    rows = []
    booking_no = 0
    classes = list(FARE_CLASSES)
    for f in flights.itertuples(index=False):
        dist, demand, seats = ROUTES[f.route]
        mean = demand * MONTH_FACTOR[f.departure_date.month] * WEEKDAY_FACTOR[f.departure_date.weekday()]
        n_pax_target = rng.poisson(mean)
        fare0 = base_fare(dist)
        # class mix: business is about 10 percent, discount classes larger
        probs = np.array([0.10, 0.12, 0.22, 0.28, 0.28])
        pax_so_far = 0
        while pax_so_far < n_pax_target:
            cls = rng.choice(classes, p=probs)
            share, window = FARE_CLASSES[cls]
            dbd = int(min(120, rng.exponential(window)))
            pax = int(rng.choice([1, 1, 1, 2, 2, 3]))
            fare = round(fare0 * share * rng.uniform(0.9, 1.1) * (1 + 0.004 * max(0, 30 - dbd)), 2)
            booking_no += 1
            rows.append({
                "booking_id": f"B{booking_no:07d}",
                "flight_id": f.flight_id,
                "booking_date": f.departure_date - pd.Timedelta(days=dbd),
                "fare_class": cls,
                "pax": pax,
                "fare_per_pax": fare,
            })
            pax_so_far += pax
    return pd.DataFrame(rows)


def inject_issues(bookings, rng):
    """Add a few realistic data problems for the quality checks to find."""
    b = bookings.copy()
    n = len(b)
    # 1. duplicated records (same booking loaded twice)
    dup = b.sample(n=int(n * 0.004), random_state=SEED)
    b = pd.concat([b, dup], ignore_index=True)
    # 2. zero or negative fares
    idx = rng.choice(b.index, size=int(n * 0.002), replace=False)
    b.loc[idx, "fare_per_pax"] = rng.choice([0.0, -1.0], size=len(idx))
    # 3. missing fare class
    idx = rng.choice(b.index, size=int(n * 0.002), replace=False)
    b.loc[idx, "fare_class"] = None
    # 4. booking date after departure (bad timestamp)
    idx = rng.choice(b.index, size=int(n * 0.001), replace=False)
    b.loc[idx, "booking_date"] = b.loc[idx, "booking_date"] + pd.Timedelta(days=200)
    return b.sample(frac=1, random_state=SEED).reset_index(drop=True)


def main():
    rng = np.random.default_rng(SEED)
    flights = make_flights()
    bookings = inject_issues(make_bookings(flights, rng), rng)
    flights.to_csv(OUT_DIR / "flights.csv", index=False)
    bookings.to_csv(OUT_DIR / "bookings.csv.gz", index=False)
    print(f"flights: {len(flights):,}  bookings: {len(bookings):,}")


if __name__ == "__main__":
    main()
