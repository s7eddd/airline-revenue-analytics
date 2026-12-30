"""Core revenue management KPIs.

Definitions used (standard airline measures):
  load factor = passengers / seats
  ASK         = seats x distance (available seat kilometres)
  RPK         = passengers x distance (revenue passenger kilometres)
  RASK        = revenue / ASK
  yield       = revenue / RPK
  average fare = revenue / passengers
All money is in QAR.
"""

import pandas as pd


def flight_level(bookings, flights):
    """One row per flight with passengers and revenue."""
    b = bookings.assign(revenue=bookings["pax"] * bookings["fare_per_pax"])
    agg = b.groupby("flight_id").agg(pax=("pax", "sum"), revenue=("revenue", "sum")).reset_index()
    f = flights.merge(agg, on="flight_id", how="left").fillna({"pax": 0, "revenue": 0.0})
    # passengers above capacity are not flown (denied or moved), so cap them
    f["pax_flown"] = f[["pax", "seats"]].min(axis=1)
    f["oversold"] = (f["pax"] - f["seats"]).clip(lower=0)
    # count revenue only for passengers who actually fly
    share = (f["pax_flown"] / f["pax"]).where(f["pax"] > 0, 0)
    f["revenue"] = f["revenue"] * share
    f["ask"] = f["seats"] * f["distance_km"]
    f["rpk"] = f["pax_flown"] * f["distance_km"]
    return f


def summarise(f, by):
    """KPIs grouped by one or more columns of the flight level table."""
    g = f.groupby(by).agg(
        flights=("flight_id", "count"),
        seats=("seats", "sum"),
        pax=("pax_flown", "sum"),
        revenue=("revenue", "sum"),
        ask=("ask", "sum"),
        rpk=("rpk", "sum"),
    )
    g["load_factor"] = g["pax"] / g["seats"]
    g["rask"] = g["revenue"] / g["ask"]
    g["yield"] = g["revenue"] / g["rpk"]
    g["avg_fare"] = g["revenue"] / g["pax"]
    return g.reset_index()


def fare_class_mix(bookings):
    b = bookings.assign(revenue=bookings["pax"] * bookings["fare_per_pax"])
    g = b.groupby("fare_class").agg(pax=("pax", "sum"), revenue=("revenue", "sum"))
    g["pax_share"] = g["pax"] / g["pax"].sum()
    g["revenue_share"] = g["revenue"] / g["revenue"].sum()
    order = ["J", "Y", "B", "M", "K"]
    return g.reindex([c for c in order if c in g.index]).reset_index()


def booking_curve(bookings, flights, max_dbd=120):
    """Share of each fare class's final passengers booked by each day before departure."""
    dep = flights.set_index("flight_id")["departure_date"]
    b = bookings.assign(dbd=(bookings["flight_id"].map(dep) - bookings["booking_date"]).dt.days)
    total = b.groupby("fare_class")["pax"].sum()
    rows = []
    for d in range(max_dbd, -1, -1):
        booked = b[b["dbd"] >= d].groupby("fare_class")["pax"].sum().reindex(total.index, fill_value=0)
        for cls, v in (booked / total).items():
            rows.append({"fare_class": cls, "dbd": d, "share_booked": v})
    return pd.DataFrame(rows)


def oversold_by_route(f):
    return f.groupby("route").agg(flights_over_capacity=("oversold", lambda s: int((s > 0).sum())),
                                  pax_over_capacity=("oversold", "sum")).reset_index()
