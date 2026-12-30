"""Build a single self-contained HTML dashboard from the pipeline outputs."""

import base64
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = ["#1f4e79", "#4f81bd", "#9bbb59", "#f79646", "#8064a2", "#7f7f7f"]
plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "axes.titleweight": "bold",
})


def _img(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def chart_monthly_revenue(by_route_month):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for i, (route, g) in enumerate(by_route_month.groupby("route")):
        ax.plot(g["month"].astype(str), g["revenue"] / 1e6, marker="o", ms=3, color=COLORS[i % 6], label=route)
    ax.set_title("Monthly revenue by route (QAR million)")
    ax.legend(fontsize=7, ncol=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    return _img(fig)


def chart_load_factor(by_route):
    d = by_route.sort_values("load_factor")
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.barh(d["route"], d["load_factor"] * 100, color=COLORS[0])
    for y, v in enumerate(d["load_factor"] * 100):
        ax.text(v + 0.5, y, f"{v:.1f}%", va="center", fontsize=8)
    ax.set_xlim(0, 105)
    ax.set_title("Load factor by route (%)")
    return _img(fig)


def chart_fare_mix(mix):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    x = range(len(mix))
    ax.bar([i - 0.2 for i in x], mix["pax_share"] * 100, width=0.4, color=COLORS[1], label="Share of passengers")
    ax.bar([i + 0.2 for i in x], mix["revenue_share"] * 100, width=0.4, color=COLORS[0], label="Share of revenue")
    ax.set_xticks(list(x), mix["fare_class"])
    ax.set_title("Fare class mix (%)")
    ax.legend(fontsize=7, frameon=False)
    return _img(fig)


def chart_booking_curve(curve):
    names = {"J": "J business", "Y": "Y full economy", "B": "B", "M": "M", "K": "K deep discount"}
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for i, cls in enumerate(["J", "Y", "B", "M", "K"]):
        g = curve[curve["fare_class"] == cls]
        ax.plot(g["dbd"], g["share_booked"] * 100, color=COLORS[i], label=names[cls], lw=1.6)
    ax.invert_xaxis()
    ax.set_xlabel("Days before departure")
    ax.set_title("Booking curve by fare class: % of final passengers booked")
    ax.legend(fontsize=7, frameon=False)
    return _img(fig)


def chart_oversold(over):
    d = over.sort_values("flights_over_capacity")
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.barh(d["route"], d["flights_over_capacity"], color=COLORS[3])
    for y, (n, p) in enumerate(zip(d["flights_over_capacity"], d["pax_over_capacity"])):
        ax.text(n + 0.3, y, f"{n} flight{'' if n == 1 else 's'}, {int(p)} pax", va="center", fontsize=8)
    ax.set_xlim(0, max(d["flights_over_capacity"].max() * 1.6, 5))
    ax.set_title("Demand above capacity: flights and passengers spilled")
    return _img(fig)


def chart_forecast(acc):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    x = range(len(acc))
    ax.bar([i - 0.2 for i in x], acc["naive_ratio_mape"] * 100, width=0.4, color=COLORS[5], label="Network ratio baseline")
    ax.bar([i + 0.2 for i in x], acc["pickup_mape"] * 100, width=0.4, color=COLORS[0], label="Pickup model")
    ax.set_xticks(list(x), [f"{d} days out" for d in acc["days_before_departure"]])
    ax.set_title("Forecast error on test flights (MAPE %, lower is better)")
    ax.legend(fontsize=7, frameon=False)
    return _img(fig)


def _table(df, fmt):
    head = "".join(f"<th>{c}</th>" for c in df.columns)
    body = ""
    for _, r in df.iterrows():
        body += "<tr>" + "".join(f"<td>{fmt.get(c, '{}').format(r[c])}</td>" for c in df.columns) + "</tr>"
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def build(totals, by_route, by_route_month, mix, curve, acc, quality, over):
    tiles = [
        ("Revenue", f"QAR {totals['revenue'] / 1e6:,.1f}M"),
        ("Passengers", f"{totals['pax']:,.0f}"),
        ("Load factor", f"{totals['load_factor'] * 100:.1f}%"),
        ("RASK", f"QAR {totals['rask']:.3f}"),
        ("Yield", f"QAR {totals['yield']:.3f}"),
        ("Average fare", f"QAR {totals['avg_fare']:,.0f}"),
        ("Flights over capacity", f"{totals['oversold_flights']:,}"),
    ]
    tiles_html = "".join(f"<div class='tile'><div class='lbl'>{a}</div><div class='val'>{b}</div></div>" for a, b in tiles)
    route_tbl = by_route[["route", "flights", "pax", "load_factor", "revenue", "rask", "yield", "avg_fare"]]
    route_html = _table(route_tbl, {
        "pax": "{:,.0f}", "load_factor": "{:.1%}", "revenue": "{:,.0f}",
        "rask": "{:.3f}", "yield": "{:.3f}", "avg_fare": "{:,.0f}",
    })
    route_tbl = route_tbl.rename(columns={"route": "Route", "flights": "Flights", "pax": "Passengers",
                                          "load_factor": "Load factor", "revenue": "Revenue (QAR)",
                                          "rask": "RASK", "yield": "Yield", "avg_fare": "Avg fare"})
    route_html = _table(route_tbl, {"Passengers": "{:,.0f}", "Load factor": "{:.1%}", "Revenue (QAR)": "{:,.0f}",
                                    "RASK": "{:.3f}", "Yield": "{:.3f}", "Avg fare": "{:,.0f}"})
    q = quality.rename(columns={"check": "Check", "rows_failed": "Rows failed", "share_of_rows": "Share of rows"})
    q["Check"] = q["Check"].str.replace("_", " ").str.capitalize()
    q_html = _table(q, {"Rows failed": "{:,}", "Share of rows": "{:.3%}"})
    a = acc.rename(columns={"days_before_departure": "Days before departure", "pickup_mape": "Pickup model MAPE",
                            "naive_ratio_mape": "Network ratio baseline MAPE"})
    acc_html = _table(a, {"Days before departure": "{:.0f}", "Pickup model MAPE": "{:.1%}",
                          "Network ratio baseline MAPE": "{:.1%}"})
    charts = [chart_monthly_revenue(by_route_month), chart_load_factor(by_route), chart_fare_mix(mix),
              chart_booking_curve(curve), chart_forecast(acc), chart_oversold(over)]
    charts_html = "".join(f"<div class='card'><img src='data:image/png;base64,{c}'></div>" for c in charts)
    return f"""<!DOCTYPE html><html><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width, initial-scale=1'>
<title>Airline Revenue Management Dashboard</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;margin:0;background:#f4f6f9;color:#1a1a1a}}
header{{background:#1f4e79;color:#fff;padding:18px 28px}}
header h1{{margin:0;font-size:20px}} header p{{margin:4px 0 0;font-size:12px;opacity:.85}}
main{{padding:20px 28px;max-width:1280px;margin:auto}}
.tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px}}
.tile{{background:#fff;border-radius:8px;padding:14px;box-shadow:0 1px 3px rgba(0,0,0,.08)}}
.lbl{{font-size:11px;color:#666;text-transform:uppercase;letter-spacing:.04em}} .val{{font-size:22px;font-weight:600;margin-top:4px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(480px,1fr));gap:14px;margin-top:16px}}
.card{{background:#fff;border-radius:8px;padding:12px;box-shadow:0 1px 3px rgba(0,0,0,.08)}} .card img{{width:100%}}
h2{{font-size:15px;margin:26px 0 8px}}
table{{border-collapse:collapse;width:100%;background:#fff;font-size:12px}}
th,td{{padding:7px 10px;border-bottom:1px solid #e5e5e5;text-align:right}} th:first-child,td:first-child{{text-align:left}}
th{{background:#eef2f7}}
</style></head><body>
<header><h1>Airline Revenue Management Dashboard</h1>
<p>Synthetic data for six routes from Doha, January to June 2026. Built with Python and pandas.</p></header>
<main><div class='tiles'>{tiles_html}</div>
<div class='grid'>{charts_html}</div>
<h2>Route performance</h2>{route_html}
<h2>Forecast accuracy on test flights (May and June)</h2>{acc_html}
<h2>Data quality checks</h2>{q_html}
</main></body></html>"""
