"""Dashboard: Can wind and solar keep up as data centres grow?

Run:  python src/app.py   and open http://127.0.0.1:8050

Requires that prepare.py and scenarios.py have been run.

Views (linked to tasks T1-T5):
  Week x hour heatmap        T1, T2  when do deficits occur, and where do data centres tip the balance
  Share bars by deficit size T3      the bigger the deficit, the larger the data centres' share
  Detail view                T4      what explains a period (click in the heatmap)
  Bars per weather year      T5      does the conclusion hold in other weather
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import yaml
from dash import Dash, Input, Output, State, ctx, dcc, html, no_update
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"

# ---------- data (column and variant names come from scenarios.py) ----------
SCEN = pd.read_parquet(PROC / "scenarios.parquet")
for c in ["omraade", "maalaar", "variant"]:
    SCEN[c] = SCEN[c].astype(str)
METRICS = pd.read_csv(PROC / "metrics.csv", parse_dates=["laengste_periode_start"])
METRICS["maalaar"] = METRICS["maalaar"].astype(str)
META = json.loads((PROC / "meta.json").read_text()) if (PROC / "meta.json").exists() else {}
CFG = yaml.safe_load((ROOT / "config" / "scenarier.yaml").read_text(encoding="utf-8"))

UDEN = "Uden datacentervækst"   # baseline variant: data centres kept at 2026 level
FAKTISK = "Faktisk"             # actual historical data
HIST = "Historisk"
AREAS = ["DK1", "DK2"]
YEARS = sorted(SCEN["vejraar"].unique().tolist())
# Only 2030 and 2035 can be selected: that is the story. Actual years appear as weather years and as the grey
# reference line ("Actual 2025") in the duration curve.
TARGETS = [str(y) for y in CFG["maalaar"]]
DC_VARIANTS = list((CFG["datacentre"].get("forloeb") or {}).keys())
# "Without data-centre growth" is not a selectable option: it is shown as the comparison in every view.
DC_LABELS = {"AF26": "AF26 (current projection)", "AF25": "AF25 (earlier, higher estimate)"}
DC_SHORT = {"AF26": "AF26", "AF25": "AF25"}
DC_HELP = ("AF26 is the Danish Energy Agency's latest forecast for data centres, 10.6 TWh a year in 2035. AF25 is "
           "last year's higher forecast of 15.6 TWh, shown for comparison. New data centres are those added after "
           "2026. The charts call them data centres for short.")

# ---------- colours (the same in every view) ----------
C = {
    # Energinet's own palette (energidataservice.dk): petrol #21515C, green-teal #4BA690 ("wind and solar power"),
    # light grey #F5F5F5, text #333333. Orange is kept for the deficit: it is the opposite of teal on the colour wheel,
    # so the problem stands out (L7 p. 11), and teal and orange are safe for colour-blind readers.
    "vind": "#4BA690",       # Energinet green-teal = wind (offshore + onshore)
    "sol": "#F5D547",        # clear yellow = solar (kept apart from the peach/orange deficit)
    "forbrug": "#3A3A3A",    # dark grey = demand (petrol is kept for data centres and for "selected")
    "uden": "#A3A3A3", "faktisk": "#A3A3A3",   # medium grey = context / without data-centre growth
    "dc": "#21515C",         # Energinet petrol (hatched) = effect of new data centres, in every view
    "markering": "#1A1A1A",  # near black = the period shown in panel 3 (an outline, never a fill)
    "underskud": "#F5BA70",  # light orange = deficit (bars and the detail view; same tone everywhere)
    "underskud_top": "#E08A2C",  # darker orange = the months with most deficit hours (the answer, highlighted; L7 p. 11)
    "grid": "#E5E5E5",
    "tekst": "#333333",      # Energinet text colour
}
# Data centres = hatched black in every bar and area (the same pattern as in the detail view)
DC_PATTERN = dict(shape="/", fgcolor=C["dc"], bgcolor="#FFFFFF", size=5, solidity=0.55)
DC_BAR = dict(color="#FFFFFF", pattern=DC_PATTERN, line=dict(color=C["dc"], width=1))
# Heatmap: each cell = one week x one hour of the day, coloured by the average residual load (MW).
# Diverging scale with 7 symmetric classes around 0 and light grey in the middle (L7 p. 22). Group palette.
HEAT_EDGES = [-3000, -1500, -250, 250, 1500, 3000]
# Surplus side desaturated (same lightness steps): the summer surplus is background (L7 p. 11)
# Surplus side in Energinet green-teal (wind and solar cover demand), deficit side orange; light grey in the middle.
# The teal steps are greyed (low saturation) and lighter than the orange ones: the large summer surplus is context,
# background, so it must not dominate the screen (L7 p. 11). Middle class light grey (L7 p. 22).
HEAT_COLORS = ["#7FA59C", "#B4CCC6", "#DCE8E5", "#EDEDED", "#FEE0B6", "#F1A340", "#B35806"]
HEAT_LABELS = ["below -3,000", "-3,000 to -1,500", "-1,500 to -250", "about 0", "250 to 1,500", "1,500 to 3,000", "above 3,000"]

# ---------- fixed scales per area ----------
# Axes do NOT rescale when the target year, data-centre projection or weather year changes. Otherwise the growth from
# 2030 to 2035, the point of the dashboard, disappears because the axis grows with the bars (L6 p. 19, L2 p. 38).
# Only the combinations a user can choose (not the actual historical years, which would stretch the axes)
_d = SCEN[SCEN["maalaar"].isin(TARGETS) & SCEN["variant"].isin(DC_VARIANTS + [UDEN])]
_d = _d.assign(u=_d["residual"] > 0, maaned=_d["dato"].dt.month)
_keys = ["omraade", "vejraar", "maalaar", "variant"]
SCALE = {}
for _a, _g in _d.groupby("omraade"):
    SCALE[_a] = dict(
        years=int(_g.groupby(_keys[1:])["u"].sum().max()),                                 # deficit hours per year
        month=int(_g.groupby(_keys[1:] + ["maaned"])["u"].sum().max()),                    # deficit hours per month
        hour=int(_g.groupby(_keys[1:] + ["time_paa_doegn"])["u"].sum().max()),             # deficit hours per hour of day
        mw=float(_g["forbrug"].max()) * 1.6,                                               # detail view (MW)
    )
del _d

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTHS_FULL = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
               "November", "December"]
# Energinet's reports are set in DIN Next (a licensed font). Barlow is a free DIN-style font (SIL Open Font License),
# bundled in assets/fonts so it works offline; DIN Next is used first where it is installed.
FONT = '"DIN Next LT Pro", Barlow, "Helvetica Neue", Arial, sans-serif'

GRAPH_CONFIG = {"displaylogo": False, "displayModeBar": False, "responsive": True}   # no Plotly toolbar


def discrete_scale(colors: list[str]) -> list:
    n = len(colors)
    return [stop for i, col in enumerate(colors) for stop in ([i / n, col], [(i + 1) / n, col])]


def fmt(x: float, d: int = 0) -> str:
    return f"{x:,.{d}f}"


def and_join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


# Split the data once into one table per (area, weather year, target year, variant), so a click does not have to
# search the whole dataset again (fast feedback after each choice, L6 p. 80).
_PARTS = {k: g for k, g in SCEN.groupby(["omraade", "vejraar", "maalaar", "variant"], sort=False)}


def _mw(twh: float) -> float:
    return twh * 1e6 / 8760


def baseline_text() -> str:
    """Data-centre load in the baseline year and the target years, generated from the config (A2)."""
    dc = CFG["datacentre"]
    parts = []
    for a in AREAS:
        b = dc["basis_TWh"][a]
        per = []
        for v, traj in (dc.get("forloeb") or {}).items():
            per.append(f"{' and '.join(f'{fmt(_mw(traj[a][y]))} MW in {y}' for y in CFG['maalaar'])} with {v}")
        parts.append(f"In {a} they use {fmt(_mw(b))} MW in 2026, then {', or '.join(per)}.")
    return ("Data centres use the same power in every hour. " + " ".join(parts)
            + " They come on top of all other demand, so the extra deficit hours are counted as theirs.")


EVENING_NIGHT = list(range(18, 24)) + list(range(0, 6))   # 18:00 to 06:00, Danish local time (12 of 24 hours)


def subset(area: str, wy: int, ty: str, variant: str) -> pd.DataFrame:
    v = FAKTISK if ty == HIST else variant
    return _PARTS.get((area, wy, ty, v), SCEN.iloc[0:0])


def metric(area: str, wy: int, ty: str, variant: str) -> pd.Series:
    v = FAKTISK if ty == HIST else variant
    m = METRICS[(METRICS["omraade"] == area) & (METRICS["vejraar"] == wy) & (METRICS["maalaar"] == ty) & (METRICS["variant"] == v)]
    return m.iloc[0]


def base_layout(fig: go.Figure, title: str, height: int | None = None) -> go.Figure:
    """Figures have no fixed height: they fill their panel, so the whole dashboard fits on one screen."""
    fig.update_layout(
        title=dict(text=title, x=0, xanchor="left", yref="container", y=1, yanchor="top", pad=dict(t=8),
                   font=dict(size=14, color="#222")),
        autosize=True, margin=dict(l=55, r=10, t=40, b=35), font=dict(family=FONT, size=12, color=C["tekst"]),
        plot_bgcolor="white", paper_bgcolor="white", legend=dict(orientation="h", y=-0.15, x=0, font=dict(size=12)),
        separators=".,",
        hoverlabel=dict(bgcolor="white", bordercolor="#BDBDBD", font=dict(family=FONT, size=12, color=C["tekst"])),
    )
    if height:
        fig.update_layout(height=height)
    fig.update_xaxes(gridcolor=C["grid"], zeroline=False)
    fig.update_yaxes(gridcolor=C["grid"], zeroline=False)
    return fig


# ---------- selected period (linked views) ----------
C["valg"] = "#21515C"   # petrol = the selected period, shown in every view


def period_bounds(period: dict | None, area: str, wy: int, ty: str, variant: str):
    p = period or default_period(area, wy, ty, variant)
    return pd.Timestamp(p["start"]), pd.Timestamp(p["end"])


def same_period(start: pd.Timestamp, end: pd.Timestamp, year: int):
    """The same calendar dates in another weather year (29 Feb becomes 28 Feb)."""
    try:
        s2 = start.replace(year=year)
    except ValueError:
        s2 = start.replace(year=year, day=28)
    return s2, s2 + (end - start)


def in_period(d: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    x = d["time_dk"].dt.tz_localize(None)
    return d[(x >= start) & (x < end)]


def period_label(start: pd.Timestamp, end: pd.Timestamp) -> str:
    last = end - pd.Timedelta(hours=1)
    return f"{start.day} {start:%b} to {last.day} {last:%b}"


# ---------- figures ----------
@lru_cache(maxsize=256)
def week_cells(area: str, wy: int, ty: str, variant: str):
    """One row per week x hour of the day with average residual load (with and without data-centre growth).
    Day 365 (and 366 in leap years) is added to week 52, so every day is counted."""
    d = subset(area, wy, ty, variant)
    dc_mode = ty != HIST and variant != UDEN
    d = d.assign(underskud=d["residual"] > 0)
    if dc_mode:
        u = subset(area, wy, ty, UDEN).set_index("time_utc")["residual"]
        d["residual_uden"] = u.reindex(d["time_utc"]).to_numpy()
        d["kun_dc"] = d["underskud"].to_numpy() & (d["residual_uden"].to_numpy() <= 0)
    else:
        d["residual_uden"] = d["residual"]
        d["kun_dc"] = False
    # One value per date and hour (the switch from summer time gives two 02:00 hours one night a year)
    dh = d.groupby(["dato", "time_paa_doegn"], as_index=False).agg(
        residual=("residual", "mean"), residual_uden=("residual_uden", "mean"),
        underskud=("underskud", "max"), kun_dc=("kun_dc", "max"))
    dh["uge"] = np.minimum((dh["dato"].dt.dayofyear - 1) // 7, 51)
    w = dh.groupby(["uge", "time_paa_doegn"]).agg(
        mw=("residual", "mean"), mw_uden=("residual_uden", "mean"), maks=("residual", "max"),
        dage=("underskud", "sum"), dc=("kun_dc", "sum"), n=("underskud", "size")).reset_index()
    w["skifter"] = dc_mode & (w["mw"] > 0) & (w["mw_uden"] <= 0)
    y0 = pd.Timestamp(f"{wy}-01-01")
    w["start"] = y0 + pd.to_timedelta(w["uge"] * 7, unit="D")
    # The week's last day is the same for every hour of the column, also in a DST week where one hour has a day less
    w["slut"] = w["start"] + pd.to_timedelta(w.groupby("uge")["n"].transform("max") - 1, unit="D")
    w["x"] = w["start"] + pd.Timedelta(hours=84)          # middle of the week
    return w, d, dc_mode


def fig_heatmap(area: str, wy: int, ty: str, variant: str, period: dict | None = None) -> go.Figure:
    """Overview (T1, T2): week x hour of the day coloured by average residual load.
    Bars along the edges: deficit hours per month and per hour, with the data-centre share in black at the base."""
    w, d, dc_mode = week_cells(area, wy, ty, variant)
    xs = sorted(w["x"].unique())
    hours = sorted(w["time_paa_doegn"].unique())
    piv = lambda col: w.pivot(index="time_paa_doegn", columns="x", values=col).reindex(index=hours, columns=xs)
    mw, mw_uden, maks, dage, n, skift = (piv(c) for c in ["mw", "mw_uden", "maks", "dage", "n", "skifter"])
    starts, slut = piv("start"), piv("slut")

    text = np.empty(mw.shape, dtype=object)
    for i, h in enumerate(hours):
        for j in range(len(xs)):
            if pd.isna(mw.iat[i, j]):
                text[i, j] = ""
                continue
            t = (f"<b>{starts.iat[i, j].day} {starts.iat[i, j]:%b} to {slut.iat[i, j].day} {slut.iat[i, j]:%b}, "
                 f"{h:02d}:00 to {h + 1:02d}:00</b><br>"
                 + (f"{fmt(mw.iat[i, j])} MW deficit on average" if mw.iat[i, j] > 0
                    else f"{fmt(-mw.iat[i, j])} MW surplus on average"))
            if dage.iat[i, j] > 0:
                t += (f"<br>Deficit on {int(dage.iat[i, j])} of {int(n.iat[i, j])} days, at most "
                      f"{fmt(maks.iat[i, j])} MW")
            if dc_mode:
                t += ("<br>" + (f"{fmt(mw_uden.iat[i, j])} MW deficit" if mw_uden.iat[i, j] > 0
                                else f"{fmt(-mw_uden.iat[i, j])} MW surplus") + " without data centres")
            if skift.iat[i, j] is True or skift.iat[i, j] == 1:
                t += "<br>In deficit only because of data centres"
            text[i, j] = t

    vals = mw.to_numpy(dtype=float)
    klasse = np.full(vals.shape, np.nan)
    ok = ~np.isnan(vals)
    klasse[ok] = np.digitize(vals[ok], HEAT_EDGES, right=True)

    fig = make_subplots(rows=2, cols=2, column_widths=[0.9, 0.1], row_heights=[0.2, 0.8],
                        shared_xaxes=True, shared_yaxes=True, horizontal_spacing=0.01, vertical_spacing=0.06,
                        specs=[[{}, None], [{}, {}]])
    fig.add_trace(go.Heatmap(
        x=xs, y=hours, z=klasse, text=text, colorscale=discrete_scale(HEAT_COLORS), zmin=-0.5,
        zmax=len(HEAT_COLORS) - 0.5, showscale=False, xgap=1, ygap=1, hovertemplate="%{text}<extra></extra>",
    ), row=2, col=1)
    sp = fig.get_subplot(2, 1)
    xref, yref = sp.xaxis.plotly_name.replace("axis", ""), sp.yaxis.plotly_name.replace("axis", "")
    shapes = []
    # Week-hours that are in deficit (on average) only because of new data centres: a petrol frame around the square
    # (a shape rather than a colour), so it stays visible in greyscale and to colour-blind users (L6 p. 81).
    if dc_mode:
        half = pd.Timedelta(hours=84)
        shapes = [dict(type="rect", xref=xref, yref=yref, x0=r.x - half, x1=r.x + half,
                       y0=r.time_paa_doegn - 0.5, y1=r.time_paa_doegn + 0.5,
                       line=dict(color=C["dc"], width=1.2), fillcolor="rgba(0,0,0,0)", layer="above")
                  for r in w[w["skifter"]].itertuples()]
    # The period shown in panel 3 (linked views, L7 p. 11), explained in the legend.
    ps, pe = period_bounds(period, area, wy, ty, variant)
    top = fig.get_subplot(1, 1)
    tx, ty_ = top.xaxis.plotly_name.replace("axis", ""), top.yaxis.plotly_name.replace("axis", "")
    # The weeks shown in panel 3: one outline around the whole columns (all 24 hours), snapped to the week squares,
    # explained in the legend. A full-height outline reads as "this period", unlike the small frames on single squares.
    half = pd.Timedelta(hours=84)
    ov = {c: min(c + half, pe) - max(c - half, ps) for c in xs}
    cols = [c for c in xs if ov[c] >= half] or [max(xs, key=lambda c: ov[c])]   # weeks mostly inside the period
    if cols:
        x0, x1 = min(cols) - half, max(cols) + half
        shapes.append(dict(type="rect", xref=xref, yref=yref, x0=x0, x1=x1, y0=-0.5, y1=hours[-1] + 0.5,
                           line=dict(color=C["markering"], width=2.5), fillcolor="rgba(0,0,0,0)", layer="above"))
    fig.layout.shapes = shapes

    d = d.assign(maaned=d["dato"].dt.month)
    m = d.groupby("maaned")[["underskud", "kun_dc"]].sum().reindex(range(1, 13), fill_value=0)
    mid = pd.to_datetime([f"{wy}-{k:02d}-15" for k in m.index])
    names = [MONTHS_FULL[k - 1] for k in m.index]
    h = d.groupby("time_paa_doegn")[["underskud", "kun_dc"]].sum()
    # The three months with most deficit hours carry their number of hours; the sentence above the chart names them
    # (no unexplained colour or bold emphasis, which first-time viewers read as an error).
    top3 = set(m["underskud"].sort_values(ascending=False).head(3).index) if m["underskud"].sum() else set()
    # customdata = ["maaned", all deficit hours, of which from new data centres]: one hover text on both parts of a bar
    mcd = [["maaned", int(m.loc[k, "underskud"]), int(m.loc[k, "kun_dc"])] for k in m.index]
    mht = "<b>%{text}</b><br>%{customdata[1]:,} deficit hours<br>%{customdata[2]:,} of them from data centres<extra></extra>"
    # The hour is named by its interval (23:00 to 24:00), so the last row is clearly the hour up to midnight
    hcd = [[int(h.loc[x, "underskud"]), int(h.loc[x, "kun_dc"]), f"{x:02d}:00 to {x + 1:02d}:00"] for x in h.index]
    hht = ("<b>%{customdata[2]}</b><br>%{customdata[0]:,} deficit hours<br>%{customdata[1]:,} of them from data centres"
           "<extra></extra>")
    if dc_mode:
        fig.add_trace(go.Bar(x=mid, y=m["kun_dc"], marker=DC_BAR, width=26 * 864e5, customdata=mcd,
                             text=names, textposition="none", showlegend=False, hovertemplate=mht), row=1, col=1)
        fig.add_trace(go.Bar(y=h.index, x=h["kun_dc"], orientation="h", marker=DC_BAR, showlegend=False,
                             customdata=hcd, hovertemplate=hht), row=2, col=2)
    fig.add_trace(go.Bar(x=mid, y=m["underskud"] - m["kun_dc"], marker_color=C["underskud"], width=26 * 864e5,
                         customdata=mcd, text=names, textposition="none", showlegend=False, hovertemplate=mht),
                  row=1, col=1)
    # Every month bar carries its number of hours, in the same small style (no emphasis on some of them)
    fig.add_trace(go.Scatter(x=list(mid), y=list(m["underskud"]), mode="text",
                             text=[f"{fmt(v)}" for v in m["underskud"]], textposition="top center",
                             textfont=dict(size=12, color="#555555"), showlegend=False, hoverinfo="skip",
                             cliponaxis=False), row=1, col=1)
    fig.add_trace(go.Bar(y=h.index, x=h["underskud"] - h["kun_dc"], orientation="h", marker_color=C["underskud"],
                         showlegend=False, customdata=hcd, hovertemplate=hht), row=2, col=2)
    fig.update_layout(barmode="stack", bargap=0.1)

    base_layout(fig, "")
    fig.update_yaxes(title=dict(text="Hour of day", font=dict(size=12)), autorange="reversed", tickvals=[0, 3, 6, 9, 12, 15, 18, 21],
                     ticktext=["00", "03", "06", "09", "12", "15", "18", "21"], showgrid=False, row=2, col=1)
    fig.update_yaxes(title=None, row=1, col=1, showticklabels=False, showgrid=False,
                     range=[0, SCALE[area]["month"] * 1.3])
    fig.update_xaxes(title=None, tickvals=mid, showgrid=False, ticktext=MONTHS,
                     range=[pd.Timestamp(f"{wy}-01-01"), pd.Timestamp(f"{wy}-12-31 23:00")], row=2, col=1)
    fig.update_xaxes(showticklabels=False, showgrid=False, row=1, col=1)
    fig.update_xaxes(title=dict(text="Deficit hours", font=dict(size=12)), nticks=2, row=2, col=2,
                     range=[0, SCALE[area]["hour"] * 1.05])
    # No zooming: a drag used to zoom the heatmap and leave it cut off
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    fig.update_layout(uirevision=f"{area}{wy}{ty}{variant}", margin=dict(t=4, b=26, r=10, l=60), dragmode=False)
    return fig


def panel_head(num: int, question: str, context: str, answer, info: str) -> list:
    """Same header in every panel: number + question (bold), optional context (grey), short answer, and a
    "How to read" link that opens the method on click (details on demand).
    The scenario (area, year, projection, weather) is only stated once, in the question at the top."""
    head = [html.Span(f"{num}.", className="num"), html.Span(question, className="q")]
    if context:
        head.append(html.Span(context, className="ctx"))
    if info:
        head.append(html.Details(className="howto", children=[html.Summary("How to read"), html.Div(info)]))
    return [html.Div(head, className="ph")] + ([html.Div(answer, className="ans")] if answer else [])


def heat_header(area: str, wy: int, ty: str, variant: str, period: dict | None = None) -> list:
    w, d, dc_mode = week_cells(area, wy, ty, variant)
    under = d[d["underskud"]]
    n_u = len(under)
    night = under["time_paa_doegn"].isin(EVENING_NIGHT).mean() if n_u else 0
    vc = under["dato"].dt.month.value_counts()
    top_m = vc[vc >= vc.iloc[min(2, len(vc) - 1)]].index.tolist() if len(vc) else []   # a tie for third names both
    months = and_join([MONTHS_FULL[k - 1] for k in top_m]) if top_m else "none"   # in order: most hours first
    # One short answer sentence that also explains why three month bars carry a number
    if n_u == 0:
        answer = "Wind and solar cover demand in every hour of this year."
    else:
        # 18:00 to 06:00 is half the day; the share is given in tenths, which is as precise as four weather years allow
        tenths = ["", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "All"]
        k = int(round(night * 10))
        if k == 5:
            when = "They are spread evenly over day and night."
        elif k > 5:
            when = f"{tenths[k]} in ten fall between 18:00 and 06:00."
        else:
            when = f"{tenths[10 - k]} in ten fall between 06:00 and 18:00."
        answer = f"{months} have the most deficit hours. {when}"
    sw = lambda col: html.Span(className="sw", style={"background": col})
    W = 40   # px per colour class; limits written under the bar (the grey middle class is "about 0")
    ticks = [(W, "3,000"), (2 * W, "1,500"), (3.5 * W, "0"), (5 * W, "1,500"), (6 * W, "3,000")]
    scale = html.Span(className="hscale", children=[
        html.Span([html.Span(className="hsw", style={"background": c}) for c in HEAT_COLORS], className="hbar"),
        html.Span([html.Span(t_, className="htk", style={"left": f"{x_}px"}) for x_, t_ in ticks], className="hticks")])
    legend = [html.Span("surplus", className="lg-t hlab"), scale, html.Span("deficit", className="lg-t hlab"),
              html.Span("MW, weekly average", className="lg-t hlab", style={"marginLeft": "8px"})]
    if dc_mode:
        legend.append(html.Span(className="lg-br"))
        legend.append(html.Span([html.Span(className="sw frame"), "in deficit only because of data centres"],
                                className="lg-i"))
    legend.append(html.Span([html.Span(className="sw sel"), "period shown in panel 3"], className="lg-i"))
    info = ("Each square is one week at one hour of the day, coloured by how far demand is above or below wind and solar "
            "on average that week. Orange means a deficit, green a surplus. A framed square is in deficit on average only "
            "because of data centres. The bars count deficit hours per month and per hour of the day. Click a square or "
            "a month bar to show that period in panel 3.")
    return panel_head(1, "Deficit through the year", "", answer, info) + [html.Div(legend, className="lg")]


def detail_key(area: str, wy: int, ty: str, variant: str, period: dict) -> html.Div:
    """The key for panel 3, written like the keys of panels 2 and 4."""
    ps, pe = period_bounds(period, area, wy, ty, variant)
    d = in_period(subset(area, wy, ty, variant), ps, pe).sort_values("time_utc")
    run, _ = longest_true_run((d["residual"] > 0).to_numpy())
    year_run = int(metric(area, wy, ty, variant)["laengste_periode_t"])
    sw = lambda style, cls="sw": html.Span(className=cls, style=style)
    items = [([sw({"background": C["vind"]})], "wind"), ([sw({"background": C["sol"]})], "solar"),
             ([sw({"background": C["underskud"]})], "deficit")]
    if variant != UDEN:
        items.append(([html.Span(className="sw hatch")], "added by data centres"))
    items.append(([sw({"background": C["forbrug"], "height": "2px"})], "demand"))
    if run > 0:
        items.append(([sw({"background": "rgba(31,42,55,0.14)"})],
                      f"longest run of the year, {fmt(run)} h" if run >= year_run
                      else f"longest run in the period, {fmt(run)} h"))
    ve = (d["havvind"] + d["landvind"] + d["sol"]).to_numpy()
    dem = d["forbrug"].to_numpy()
    out = [html.Span(s_ + [t_], className="lg-i") for s_, t_ in items]
    if len(ve) and ve.max() > 1.32 * min(max(ve.max(), dem.max()), 2.2 * dem.max()):
        out.append(html.Span("the highest wind and solar peaks go above the top of the chart", className="lg-t"))
    return html.Div(out, className="lg")


def detail_header(area: str, wy: int, ty: str, variant: str, period: dict, preset: str | None = None) -> list:
    ps, pe = period_bounds(period, area, wy, ty, variant)
    deficit, n, only, gap = detail_stats(area, wy, ty, variant, period)
    is_month = ps.day == 1 and (pe - ps).days in (28, 29, 30, 31) and ps.hour == 0
    why = "" if (preset is not None or is_month) else "chosen in panel 1"   # a selected button or month already says it
    d = in_period(subset(area, wy, ty, variant), ps, pe).sort_values("time_utc")
    run, _ = longest_true_run((d["residual"] > 0).to_numpy())
    if deficit == 0:
        answer = "Wind and solar cover demand in every hour of this period."
    else:
        dc_part = ("" if variant == UDEN else ", none of them because of data centres" if only <= 0 else
                   f", {fmt(only)} of them because of data centres")
        answer = f"{fmt(deficit)} of the {fmt(n)} hours are in deficit{dc_part}."
    info = ("Wind is green and solar yellow. Orange shows how far they fall short of demand, and the hatched band is the "
            "extra deficit from data centres, which is the same in every hour. The grey background marks the longest "
            "deficit run in the period. Longest run shows at least seven days around the year's longest run. Times are "
            "Danish local time.")
    when = f"{period_label(ps, pe)}, {wy} weather"   # the weather year, not the target year
    return panel_head(3, "Hour by hour", f"{when}, {why}" if why else when,
                      answer, info)


@lru_cache(maxsize=16)
def peak_demand(area: str, ty: str) -> float:
    return float(SCEN[(SCEN["omraade"] == area) & (SCEN["maalaar"] == ty) & (SCEN["variant"] == UDEN)]["forbrug"].max())


def size_header(area: str, wy: int, ty: str, variant: str) -> list:
    thr, uden, med, share = size_stats(area, wy, ty, variant)
    mw = dc_mw(area, wy, ty, variant)
    # New data centres are the same load in every hour. Near a size limit that small lift pushes many hours over it,
    # which is why the shares grow with the size. The text says "only because of" for that reason.
    if len(thr) > 1 and mw > 0:
        answer = (f"New data centres add {fmt(mw)} MW in every hour. Without them, {fmt(uden[-1])} hours would exceed "
                  f"{fmt(thr[-1])} MW instead of {fmt(med[-1])}.")
    else:
        answer = f"Without new data centres there would be {fmt(uden[0])} deficit hours instead of {fmt(med[0])}."
    k = headline_index(thr)
    info = (f"Each bar covers the hours of the year with a deficit above a given size. The hatched part is the hours "
            f"that are above it only because new data centres add {fmt(mw)} MW in every hour. For the larger sizes, most "
            f"of the deficit in those hours was there already. The orange part is the hours that would be above it "
            f"anyway.")
    key = html.Div(className="lg", children=[
        html.Span([html.Span(className="sw hatch"), "above the size only because of data centres"], className="lg-i"),
        html.Span([html.Span(className="sw", style={"background": C["underskud"]}), "above it anyway"],
                  className="lg-i")])
    return panel_head(2, "Size of the deficits", "", answer, info) + [key]


def years_header(area: str, ty: str, variant: str, wy: int | None = None) -> list:
    uden, med, extra = year_stats(area, ty, variant)
    spread = max(med) - min(med)          # the variation the bars show (with data-centre growth), A3
    lo_hi = fmt(min(extra)) if min(extra) == max(extra) else f"{fmt(min(extra))} to {fmt(max(extra))}"
    # No verdict on "what matters more": four weather years are too few to rank the two. The chart shows both.
    answer = (f"Depending on the weather, data centres add {lo_hi} deficit hours. The total ranges from "
              f"{fmt(min(med))} to {fmt(max(med))}.")
    info = ("A weather year is the hour-by-hour wind, solar and demand pattern of that year, scaled up to the target "
            "year. The number above each bar is all deficit hours, and the number below it is how many of them data "
            "centres add, shown hatched. Click a bar to show that weather year in every panel. Four recent years cannot "
            "show a rare, extreme windless winter.")
    return panel_head(4, "Weather years", "", answer, info)


def story(area: str, wy: int, ty: str, variant: str) -> list:
    """The answer to the problem statement, computed from the data. Two short plain sentences: no bold phrases and
    no brackets (the lead text in Energinet's reports has neither)."""
    d = subset(area, wy, ty, variant)
    if (d["residual"] > 0).mean() == 0:
        return ["Wind and solar cover demand in every hour."]
    thr, uden, med, share = size_stats(area, wy, ty, variant)
    k = headline_index(thr)
    m, u = metric(area, wy, ty, variant), metric(area, wy, ty, UDEN)
    dh = int(m["underskudstimer"] - u["underskudstimer"])
    first = f"New data centres add {fmt(dh)} deficit hours."
    if not thr[k] or uden[k] == 0:
        return [first]
    r = med[k] / uden[k]
    # The words are chosen from the numbers, so the sentence is true in every scenario
    change = ("more than triple" if r > 3.05 else "almost triple" if r >= 2.85 else
              "more than double" if r > 2.05 else "almost double" if r >= 1.85 else f"rise by {100 * (r - 1):.0f}%")
    nb = "\u00a0"   # non-breaking space: a number and its unit never end up on two lines
    return [f"{first} Hours with a deficit above {fmt(thr[k])}{nb}MW {change}, from {fmt(uden[k])} to "
            f"{fmt(med[k])}."]


def share_above(area: str, wy: int, ty: str, variant: str, t: float) -> float:
    """Share (%) of the hours with a deficit above t MW that are due to data-centre growth."""
    u = int((subset(area, wy, ty, UDEN)["residual"] > t).sum())
    m = int((subset(area, wy, ty, variant)["residual"] > t).sum())
    return 100 * (m - u) / m if m else 0.0


THRESHOLDS = [0, 1000, 2000, 3000, 4000, 5000, 6000]   # MW
HEADLINE_MW = 3000   # the same size in the headline for every scenario, so scenarios can be compared


@lru_cache(maxsize=256)
def area_thresholds(area: str, ty: str) -> tuple:
    """The deficit sizes shown for an area and target year: those with enough hours (without new data centres)
    in EVERY weather year, so switching weather year never changes the bars or the size named in the headline."""
    keep = []
    for t in THRESHOLDS:
        if all((subset(area, wy, ty, UDEN)["residual"].to_numpy() > t).sum() >= MIN_BASE_HOURS for wy in YEARS):
            keep.append(t)
    return tuple(keep) or (0,)


def size_stats(area: str, wy: int, ty: str, variant: str):
    """Hours above each deficit size, without and with data-centre growth, and the data centres' share."""
    r_u = subset(area, wy, ty, UDEN)["residual"].to_numpy()
    r_m = subset(area, wy, ty, variant)["residual"].to_numpy() if variant != UDEN else r_u
    thr = list(area_thresholds(area, ty))
    uden = [int((r_u > t).sum()) for t in thr]
    med = [int((r_m > t).sum()) for t in thr]
    share = [100 * (m - u) / m if m else 0 for m, u in zip(med, uden)]
    return thr, uden, med, share


@lru_cache(maxsize=256)
def year_stats(area: str, ty: str, variant: str):
    uden = [int((subset(area, wy, ty, UDEN)["residual"] > 0).sum()) for wy in YEARS]
    med = [int((subset(area, wy, ty, variant)["residual"] > 0).sum()) for wy in YEARS]
    return uden, med, [m - u for m, u in zip(med, uden)]


def longest_true_run(mask: np.ndarray) -> tuple[int, int]:
    """Length and start index of the longest run of True. The same definition as the key figure
    'Longest stretch in deficit': consecutive hours with positive residual load, no gaps allowed (A1)."""
    best = cur = 0
    start = best_start = -1
    for i, v in enumerate(mask):
        if v:
            if cur == 0:
                start = i
            cur += 1
            if cur > best:
                best, best_start = cur, start
        else:
            cur = 0
    return best, best_start


def detail_stats(area: str, wy: int, ty: str, variant: str, period: dict):
    d = in_period(subset(area, wy, ty, variant), *period_bounds(period, area, wy, ty, variant))
    u = subset(area, wy, ty, UDEN)
    u = u[u["time_utc"].isin(d["time_utc"])].sort_values("time_utc")
    d = d.sort_values("time_utc")
    ve = (d["havvind"] + d["landvind"] + d["sol"]).to_numpy()
    deficit = int((d["residual"] > 0).sum())
    only = int(((d["forbrug"].to_numpy() - ve) > 0).sum() - ((u["forbrug"].to_numpy() - ve) > 0).sum())
    gap = float(np.maximum(d["forbrug"].to_numpy() - ve, 0).max()) if len(d) else 0.0
    return deficit, len(d), only, gap


MIN_BASE_HOURS = 50   # size classes with fewer hours (without data centres) are left out: % of a tiny base misleads


def headline_index(thr: list) -> int:
    """The bar used in the headline: HEADLINE_MW if shown, otherwise the largest size shown."""
    return thr.index(HEADLINE_MW) if HEADLINE_MW in thr else len(thr) - 1


def dc_mw(area: str, wy: int, ty: str, variant: str) -> float:
    """New data centres' load in MW: the same in every hour, so it is simply the difference in residual load."""
    if variant == UDEN:
        return 0.0
    return float(subset(area, wy, ty, variant)["residual"].mean() - subset(area, wy, ty, UDEN)["residual"].mean())


def fig_duration(area: str, wy: int, ty: str, variant: str, period: dict | None = None) -> go.Figure:
    """T3: how large are the deficits, and how much do data centres add?
    One 100% bar per deficit size: black = share of those hours that exist only because of data-centre growth,
    orange = hours that would happen anyway. The black share grows with the size of the deficit, which is the
    message - visible without reading a number. Same colours and stacked-bar language as the rest of the dashboard
    (L7 p. 9), horizontal so it is not confused with the weather-year bars (L6 p. 39), zero baseline (L2 p. 38),
    and the finding written as a sentence above the chart (L2 p. 80)."""
    thr, uden, med, share = size_stats(area, wy, ty, variant)
    y = ["All deficit hours" if t == 0 else f"Deficit above {fmt(t)} MW" for t in thr]
    pushed = ["in deficit only because of data centres" if t == 0 else
              f"above {fmt(t)} MW only because of data centres" for t in thr]
    anyway = ["in deficit anyway" if t == 0 else f"above {fmt(t)} MW anyway" for t in thr]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=share, y=y, orientation="h", marker=DC_BAR, name="Only because of data-centre growth",
        customdata=[[m - u, ps_] for m, u, ps_ in zip(med, uden, pushed)],
        hovertemplate="%{customdata[0]:,} hours %{customdata[1]}<extra></extra>"))
    # (the orange part's hover below also gives its share)
    fig.add_trace(go.Bar(
        x=[100 - v for v in share], y=y, orientation="h", marker_color=C["underskud"], name="Would happen anyway",
        customdata=[[u, a_] for u, a_ in zip(uden, anyway)],
        hovertemplate="%{customdata[0]:,} hours %{customdata[1]}<extra></extra>"))
    # Every label the same size and in the same place: a column to the right of the bars. (A bigger label on one bar
    # and labels jumping inside/outside the bar looked like errors to the domain expert.)
    for yi, m, u in zip(y, med, uden):
        fig.add_annotation(x=100, y=yi, xanchor="left", xshift=8, showarrow=False, align="left",
                           text=f"{fmt(m - u)} of {fmt(m)} h", font=dict(size=12, color=C["tekst"]))

    base_layout(fig, "")
    fig.update_layout(barmode="stack", bargap=0.38, margin=dict(t=8, b=28, l=150, r=112), showlegend=False)
    fig.update_xaxes(title=None, range=[0, 100], tickvals=[0, 25, 50, 75, 100],
                     ticktext=["0%", "25%", "50%", "75%", "100%"], showgrid=True)
    fig.update_yaxes(title=None, autorange="reversed", showgrid=False, ticksuffix="  ")
    return fig


def fig_detail(area: str, wy: int, ty: str, variant: str, period: dict) -> go.Figure:
    """T4: what explains the period? Wind and solar stacked; the gap up to demand is filled as an area:
    orange = deficit that would exist anyway, black = extra deficit added by data-centre growth.
    (Replaces tick marks, which test users did not understand: an area shows both where and how much.)"""
    d = subset(area, wy, ty, variant)
    start, end = pd.Timestamp(period["start"]), pd.Timestamp(period["end"])
    d = in_period(d, start, end).sort_values("time_utc")
    x = d["time_dk"].dt.tz_localize(None)
    wind = (d["havvind"] + d["landvind"]).to_numpy()
    sol = d["sol"].to_numpy()
    ve = wind + sol
    dem = d["forbrug"].to_numpy()
    fig = go.Figure()
    for y, label, col in [(wind, "Wind", C["vind"]), (sol, "Solar", C["sol"])]:
        fig.add_trace(go.Scatter(x=x, y=y, name=label, stackgroup="ve", mode="lines",
                                 line=dict(width=0.5, color=col), fillcolor=col, hoverinfo="skip"))
    dc_mode = ty != HIST and variant != UDEN
    if dc_mode:
        u = subset(area, wy, ty, UDEN)
        dem_u = u[u["time_utc"].isin(d["time_utc"])].sort_values("time_utc")["forbrug"].to_numpy()
    else:
        dem_u = dem
    top_u = np.maximum(ve, dem_u)          # top of the deficit that would exist anyway
    top = np.maximum(ve, dem)              # top of the total deficit
    base = go.Scatter(x=x, y=ve, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_trace(base)
    fig.add_trace(go.Scatter(x=x, y=top_u, mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor=C["underskud"], name="Deficit",
                             hoverinfo="skip"))
    if dc_mode:
        # Hatched (form, not only colour) so it cannot be mistaken for the demand line, and works in greyscale (L6 p. 81)
        fig.add_trace(go.Scatter(x=x, y=top, mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor="rgba(255,255,255,0)",
                                 fillpattern=DC_PATTERN,
                                 name="From new data centres",
                                 hoverinfo="skip"))
    # One hover text per hour, in the order of the key: wind, solar, demand, then the deficit (only when there is one)
    d_tot = np.maximum(dem - ve, 0)
    d_dc = (top - top_u) if dc_mode else np.zeros(len(ve))
    tips = []
    for x_, w_, s_, dm_, dt_, dd_ in zip(x, wind, sol, dem, d_tot, d_dc):
        t_ = (f"<b>{x_.day} {x_:%b}, {x_.hour:02d}:00 to {x_.hour + 1:02d}:00</b><br>"
              f"Wind: {fmt(w_)} MW<br>Solar: {fmt(s_)} MW<br>Demand: {fmt(dm_)} MW")
        if dt_ > 0:
            t_ += f"<br><b>Deficit: {fmt(dt_)} MW</b>"
            if dd_ > 0:
                t_ += f"<br>{fmt(dd_)} MW of it from data centres"
        tips.append(t_)
    fig.add_trace(go.Scatter(x=x, y=dem, name="Demand", mode="lines", line=dict(color=C["forbrug"], width=1.8),
                             hoverinfo="skip"))
    # Invisible full-height column per hour carries the hover, so it works anywhere above that hour
    fig.add_trace(go.Bar(x=x + pd.Timedelta(minutes=30), y=[float(min(max(ve.max(), dem.max()), 2.2 * dem.max()))] * len(x),
                         width=3600000, marker=dict(color="rgba(0,0,0,0)", line=dict(width=0)), opacity=0,
                         hovertext=tips, showlegend=False,
                         hovertemplate="%{hovertext}<extra></extra>", hoverlabel=dict(align="left")))
    # The longest stretch of consecutive deficit hours in the period, shaded: the same definition as the key figure (A1)
    run, rs = longest_true_run((d["residual"] > 0).to_numpy())
    if run > 0:
        fig.add_vrect(x0=x.iloc[rs], x1=x.iloc[rs + run - 1] + pd.Timedelta(hours=1), fillcolor="rgba(31,42,55,0.07)",
                      line_width=0, layer="below")
        # Named in the legend instead of a label in the chart, so it can never collide with the deficit label

    # Direct labels at the largest shortfall, the same maximum the text above names (A5; L2 p. 80)
    gap = np.maximum(dem - ve, 0)
    if len(gap) and gap.max() > 0:
        i = int(np.argmax(gap))
        pos = i / max(len(gap) - 1, 1)
        xa = "left" if pos < 0.5 else "right"   # the label always grows towards the middle, never out of the plot
        extra_i = (top - top_u)[i] if dc_mode else 0
        # The label sits high up in the chart with a line down to the point, so it never covers the dip it describes
        ymax = float(min(max(ve.max(), dem.max()), 2.2 * dem.max()))   # very high wind/solar peaks are cut off
        fig.update_yaxes(range=[0, ymax * 1.32])   # fixed headroom for the label, so it cannot stretch the axis
        # One-line label at the top of the chart with a thin line down to the point: it never covers the dip
        fig.add_shape(type="line", x0=x.iloc[i], x1=x.iloc[i], y0=dem[i], y1=ymax * 1.25,
                      line=dict(width=0.75, color="#706F6F"), layer="above")
        fig.add_annotation(x=x.iloc[i], y=1, yref="paper", showarrow=False,
                           text=(f"Largest deficit of the year, {fmt(gap[i])} MW"
                                 if gap[i] >= float(subset(area, wy, ty, variant)["residual"].max()) - 0.5
                                 else f"Largest in the period, {fmt(gap[i])} MW"),
                           font=dict(size=12, color="#575756"), bgcolor="rgba(255,255,255,0.9)",
                           xanchor=xa, yanchor="top")
    base_layout(fig, "")
    fig.update_yaxes(title="MW", tickformat=",")
    days = (end - start).days
    dtick = 864e5 if days <= 8 else (2 * 864e5 if days <= 16 else (3 * 864e5 if days <= 24 else 7 * 864e5))
    # The axis covers exactly the chosen period and the ticks start at its first day. Daily ticks sit in the middle of
    # their day ("period"); weekly ticks sit exactly on the date they name ("instant"), so they are never days off.
    fig.update_xaxes(title=None, tickformat="%-d %b", hoverformat="%-d %b %H:00", dtick=dtick, tickangle=0,
                     ticklabelmode="period" if dtick == 864e5 else "instant", range=[start, end],
                     tick0=start.normalize())
    if dtick != 864e5:
        # Ticks exactly on the dates they name, starting with the first day. A small margin before the first day
        # keeps its label clear of the 0 on the y axis.
        step = pd.Timedelta(milliseconds=dtick)
        pad = (end - start) * 0.025
        fig.update_xaxes(tickmode="array", tickvals=list(pd.date_range(start.normalize(), end, freq=step)),
                         range=[start - pad, end])
    fig.update_layout(hovermode="closest", showlegend=False, bargap=0, margin=dict(t=6, b=25, l=50))
    fig.update_xaxes(showspikes=True, spikemode="across", spikethickness=1, spikedash="dot", spikecolor="#8A8A8A",
                     spikesnap="cursor")
    return fig


def fig_years(area: str, ty: str, variant: str, wy_sel: int | None = None, period: dict | None = None) -> go.Figure:
    """T5: does the conclusion hold in other weather? One stacked bar per weather year on a common zero baseline
    (L8 p. 17, L6 p. 19). Black at the base = extra deficit hours due to data-centre growth; orange on top = deficit
    hours without data-centre growth. Same colours and structure as the month bars above the heatmap."""
    dc_mode = variant != UDEN
    uden = [int((subset(area, wy, ty, UDEN)["residual"] > 0).sum()) for wy in YEARS]
    med = [int((subset(area, wy, ty, variant)["residual"] > 0).sum()) for wy in YEARS] if dc_mode else uden
    extra = [m - u for m, u in zip(med, uden)]
    # Under each year: how many hours new data centres add (one rule for every bar, not a label that jumps around)
    x = [(f"<b>{y}</b>" if y == wy_sel else str(y))
         + (f"<br><span style='font-size:12px;color:#555555'>{fmt(e)} h added</span>" if dc_mode else "")
         for y, e in zip(YEARS, extra)]
    ycd = [[y, int(m_), int(e_)] for y, m_, e_ in zip(YEARS, med, extra)]
    yht = ("<b>%{customdata[0]} weather</b><br>%{customdata[1]:,} deficit hours"
           + ("<br>%{customdata[2]:,} of them from data centres" if dc_mode else "") + "<extra></extra>")
    fig = go.Figure()
    if dc_mode:
        fig.add_trace(go.Bar(x=x, y=extra, name="Extra deficit hours due to data-centre growth", marker=DC_BAR,
                             customdata=ycd, hovertemplate=yht))
    fig.add_trace(go.Bar(x=x, y=uden, name="Deficit hours without data-centre growth", marker_color=C["underskud"],
                         customdata=ycd, hovertemplate=yht))
    op = [1 if y == wy_sel else 0.55 for y in YEARS]
    for tr in fig.data:
        tr.marker.opacity = op
    # Total above the bar; the data-centre part written ON the hatched part it describes, so it is clear that the
    # total already includes it (a label like "2,942 (+424)" could be read as "add 424 on top").
    labels = [f"<b>{fmt(m)} h</b>" if y == wy_sel else f"{fmt(m)} h" for m, y in zip(med, YEARS)]
    fig.add_trace(go.Scatter(x=x, y=med, mode="text", text=labels, textposition="top center", showlegend=False,
                             hoverinfo="skip", textfont=dict(size=12)))

    if False:   # arrow removed: the "+X" label above each bar already says it (each number once)
        j = YEARS.index(wy_sel)
        # label sits inside the orange part of the bar (fixed axis = bars can be short), arrow down to the hatched part
        fig.add_annotation(x=x[j], y=extra[j] / 2, ax=0, ayref="y", ay=max(extra[j] + uden[j] * 0.5, extra[j] * 2.5),
                           showarrow=True, arrowhead=2, arrowwidth=1.2, bgcolor="rgba(255,255,255,0.8)",
                           arrowcolor=C["dc"], text=f"<b>+{fmt(extra[j])} h</b><br>from data-<br>centre growth",
                           font=dict(size=12, color=C["tekst"]))
    base_layout(fig, "")
    fig.update_layout(barmode="stack", bargap=0.4, margin=dict(t=22, b=40), showlegend=False)
    fig.update_yaxes(title=dict(text="Deficit hours", font=dict(size=12)), range=[0, SCALE[area]["years"] * 1.18],
                     tickformat=",")
    fig.update_xaxes(title=dict(text="Weather year", font=dict(size=12)), showgrid=False, tickangle=0,
                     type="category")   # years are categories, not numbers
    return fig


PRESETS = [{"label": "Longest run", "value": "longest"}, {"label": "Biggest deficit", "value": "largest"},
           {"label": "Biggest effect of data centres", "value": "dc"}]
PRESET_TEXT = {"longest": "the year's longest unbroken deficit", "largest": "the week with the year's biggest deficit",
               "dc": "the week most affected by data centres"}


def window(wy: int, centre: pd.Timestamp, days: int = 7) -> dict:
    """A period of `days` around a point in time, kept within the weather year."""
    y0, y1 = pd.Timestamp(f"{wy}-01-01"), pd.Timestamp(f"{wy + 1}-01-01")
    s = (centre - pd.Timedelta(days=days / 2)).normalize()
    s = min(max(s, y0), y1 - pd.Timedelta(days=days))
    return {"start": str(s), "end": str(s + pd.Timedelta(days=days))}


def preset_period(preset: str | None, area: str, wy: int, ty: str, variant: str) -> dict:
    if preset == "largest":
        d = subset(area, wy, ty, variant)
        t = d.loc[d["residual"].idxmax(), "time_dk"].tz_localize(None)
        return window(wy, t)
    if preset == "dc" and variant != UDEN:
        d = subset(area, wy, ty, variant).sort_values("time_utc")
        u = subset(area, wy, ty, UDEN).set_index("time_utc")["residual"].reindex(d["time_utc"]).to_numpy()
        only = pd.Series(((d["residual"].to_numpy() > 0) & (u <= 0)).astype(int))
        roll = only.rolling(168, min_periods=1).sum()          # hours in the past 7 days
        if roll.max() > 0:
            end = d["time_dk"].iloc[int(roll.idxmax())].tz_localize(None)
            return window(wy, end - pd.Timedelta(hours=84))
    return default_period(area, wy, ty, variant)


def default_period(area: str, wy: int, ty: str, variant: str) -> dict:
    """Default: the longest deficit period, with one day of margin on each side."""
    m = metric(area, wy, ty, variant)
    if pd.isna(m["laengste_periode_start"]) or m["laengste_periode_t"] == 0:
        s = pd.Timestamp(f"{wy}-01-08")
        return {"start": str(s), "end": str(s + pd.Timedelta(days=7))}
    run_start = pd.Timestamp(m["laengste_periode_start"]).tz_localize(None)
    run_end = run_start + pd.Timedelta(hours=int(m["laengste_periode_t"]))
    s = run_start.normalize() - pd.Timedelta(days=1)
    e = (run_end + pd.Timedelta(days=1)).ceil("D")       # round UP, so the whole stretch is always inside (A1)
    if (e - s) < pd.Timedelta(days=7):
        e = s + pd.Timedelta(days=7)
    # Keep the period within the weather year
    y0, y1 = pd.Timestamp(f"{wy}-01-01"), pd.Timestamp(f"{wy + 1}-01-01")
    s, e = max(s, y0), min(e, y1)
    return {"start": str(s), "end": str(e)}


# ---------- layout ----------
def kpi(id_: str, label: str, tip: str = "") -> html.Div:
    # label, big number, plain note about the big number, then the hatched data-centre part
    return html.Div([html.Div(label, className="lbl"), html.Div(id=id_, className="val"),
                     html.Div([html.Span(id=id_ + "-u", className="base"), html.Span(id=id_ + "-d", className="delta")])],
                    className="kpi")


def pills(id_: str, options: list, value) -> dcc.RadioItems:
    return dcc.RadioItems(options, value, id=id_, inline=True, className="pills")


banners = []
if META.get("syntetisk"):
    banners.append(html.Div("SYNTHETIC TEST DATA: the numbers are made up and must not be used in the article.",
                            className="banner red"))
if CFG.get("status") != "AF26":
    banners.append(html.Div("The scenario parameters in config/scenarier.yaml are examples, not AF26.", className="banner amber"))

app = Dash(__name__, title="Wind, solar and data centres | Energinet student prototype")
# Partner logo: src/assets/energinet_logo.png (the original file, only the white margin trimmed, never recoloured).
# It sits on a white bar because the blue part of the logo disappears on a dark background.
# Without the file the header shows the partner's name as plain text.
_ASSETS = Path(__file__).resolve().parent / "assets"
LOGO = next((f.name for f in sorted(_ASSETS.glob("energinet_logo.*"))), None) if _ASSETS.exists() else None
app.index_string = app.index_string.replace("</head>", """<style>
*{box-sizing:border-box}
html,body{height:100%;margin:0}
@font-face{font-family:Barlow;font-weight:300;src:url(/assets/fonts/barlow-latin-300-normal.woff2) format("woff2")}
@font-face{font-family:Barlow;font-weight:400;src:url(/assets/fonts/barlow-latin-400-normal.woff2) format("woff2")}
@font-face{font-family:Barlow;font-weight:500 800;src:url(/assets/fonts/barlow-latin-500-normal.woff2) format("woff2")}
/* Type scale taken from Energinet's annual report 2025, translated to screen:
   12 px  labels, legends, axes, notes (report: 9.5 pt light grey text and uppercase labels)
   15 px  panel answers (report: body text; weight, not size, marks sub-headings)
   20 px  the question and its answer at the top (report: 13.5-14 pt light lead text)
   30 px  key figures (report: large regular-weight numbers with an uppercase grey label above)
   Emphasis is Medium weight, never bold: the report uses DIN Next Light/Regular/Medium only. */
body{font-family:"DIN Next LT Pro",Barlow,"Helvetica Neue",Arial,sans-serif;font-weight:400;background:#F5F5F5;color:#1E1E1E;-webkit-font-smoothing:antialiased}
b,strong{font-weight:500}
/* One screen (domain expert's wish), one calm surface, sections separated by space and hairlines rather than boxes */
.wrap{height:100vh;min-height:800px;display:flex;flex-direction:column;gap:10px;padding:0 20px 12px}
/* Header bar: partner, product name, help. Kept quiet so the question below gets the attention */
.top{display:flex;align-items:center;gap:14px;margin:0 -20px;padding:8px 20px;background:#fff;border-bottom:3px solid #21515C}
.logo{height:20px;display:block}
.partner{font-size:14px;font-weight:bold;color:#21515C}
.sep{width:1px;height:20px;background:#D2D2D2}
.brand{font-size:15px;font-weight:500;color:#21515C;letter-spacing:.01em}
.sub{color:#5B6472;font-size:12px}
.tag{font-size:12px;color:#666666;margin-left:auto}
.info{position:relative;font-size:12px;margin-left:auto}
.info h4{margin:8px 0 2px;font-size:12px;color:#21515C}.info p{margin:0 0 6px}
.info summary{cursor:pointer;color:#21515C;list-style:none;text-decoration:underline}
.info div{position:absolute;right:0;top:22px;width:520px;max-height:70vh;overflow:auto;z-index:1000;background:#fff;border:1px solid #D2D2D2;padding:10px 14px;
  box-shadow:0 4px 16px rgba(0,0,0,.18);font-size:12px;color:#444;line-height:1.45}
.banner{padding:5px 10px;border-radius:2px;font-size:12px;font-weight:bold}
.red{background:#fde2e1;color:#8a1c14}.amber{background:#fff1d6;color:#7a4b00}
/* Question (the controls, read as a sentence) -> answer -> key numbers */
.intro{display:flex;align-items:flex-end;gap:32px}
.qa{flex:1;min-width:0}
.query{font-size:18px;font-weight:400;line-height:1.8;color:#1E1E1E}
.query .grp{white-space:nowrap}#ty{margin-right:0}
/* Segmented controls: all options visible (recognition rather than recall), compact enough to sit inside a sentence */
.pills{display:inline-flex;vertical-align:middle;border:1px solid #BDBDBD;border-radius:3px;overflow:hidden;background:#fff;margin:0 3px}
.pills label{color:#333333;display:inline-block;margin:0;padding:1px 11px;border-left:1px solid #E3E6EA;
  font-size:16px;cursor:pointer;line-height:1.5}
.pills label:first-child{border-left:none}
.pills label:hover{background:#EAEFF0}
.pills input{display:none}.pills label:has(input:checked){background:#21515C;color:#fff;font-weight:500}
.pills label:has(input:checked) *{color:#fff}
/* newer Dash wraps each radio in extra spans: hide the radio wrapper and remove default spacing */
.pills .dash-options-list-option-wrapper{display:none}
.pills .dash-options-list-option{margin:0;gap:0;min-width:0;width:auto}
/* "How to read": a plain text link that opens a box on click (no icon) */
.howto{position:relative;margin-left:auto;font-size:12px;font-weight:normal}
.howto summary{cursor:pointer;color:#706F6F;list-style:none;text-decoration:underline;text-decoration-color:#BDBDBD;white-space:nowrap}
.howto summary::-webkit-details-marker{display:none}
.howto summary:hover{color:#21515C}
.howto div{position:absolute;right:0;top:20px;width:380px;z-index:1000;background:#fff;border:1px solid #D2D2D2;padding:10px 14px;
  box-shadow:0 4px 16px rgba(0,0,0,.18);color:#444;line-height:1.45;white-space:normal}
.c2 .howto div,.c4 .howto div{top:auto;bottom:20px}
.story{font-size:20px;font-weight:300;line-height:1.35;margin-top:6px;color:#21515C}
.context{font-size:12px;color:#555555;margin:3px 0 0 0}
.kpiwrap{flex-shrink:0;display:flex;flex-direction:column;gap:4px}
.kpis{display:flex;gap:16px;padding-bottom:2px}
.kpilegend{font-size:12px;color:#575756;border-top:1px solid #E0E0E0;padding-top:4px;max-width:500px;line-height:1.4}
.kpi .lbl{font-size:12px;color:#706F6F;text-transform:uppercase;letter-spacing:.04em}
.kpi .val{font-size:30px;font-weight:400;line-height:1.1;color:#21515C;font-variant-numeric:tabular-nums}
.kpi .unit{font-size:12px;font-weight:normal;color:#555555}
.kpi-pos .val{color:#2F6E3E}
.kpi .delta{display:block;font-size:12px;font-weight:500;white-space:nowrap}.kpi .base{display:block;font-size:12px;color:#706F6F}
#k-surplus-d{font-weight:500;color:#1E1E1E}
/* The four panels on one white sheet, divided by hairlines */
.sheet{flex:1;min-height:0;background:#fff;border:1px solid #E0E0E0;
  display:grid;grid-template-columns:1.6fr 1fr;grid-template-rows:1.35fr 1fr}
.cell{min-height:0;display:flex;flex-direction:column;padding:8px 12px 4px}
.cell .dash-graph,.cell .js-plotly-plot{flex:1;min-height:0}
.c1{grid-row:1;grid-column:1;border-right:1px solid #E5E5E5;border-bottom:1px solid #E5E5E5}
.c3{grid-row:1;grid-column:2;border-bottom:1px solid #E5E5E5}
.c2{grid-row:2;grid-column:1;border-right:1px solid #E5E5E5}
.c4{grid-row:2;grid-column:2}
.ph{display:flex;align-items:baseline;gap:8px}
.num{font-size:12px;font-weight:500;color:#21515C;letter-spacing:.06em}
.q{font-size:12px;font-weight:500;white-space:nowrap;text-transform:uppercase;letter-spacing:.06em;color:#21515C}.ctx{font-size:12px;color:#706F6F}
.ans{font-size:15px;font-weight:400;color:#1E1E1E;line-height:1.35;margin:3px 0 3px 18px}
.lg{display:flex;flex-wrap:wrap;align-items:center;gap:2px 10px;font-size:12px;color:#575756;padding:2px 0 0 18px}
.lg .lg-i .sw{margin:0}.lg .lg-i[title]{margin:0 -7px 0 0}.lg .lg-i[title]+.lg-t{margin-left:7px}
.lg-br{flex-basis:100%;height:0}
.hscale{display:inline-block;position:relative;width:280px;height:26px;margin:0 6px}
.hbar{display:flex}.hlab{align-self:flex-start;line-height:10px}.hsw{display:inline-block;width:40px;height:10px}
.hticks{position:absolute;left:0;top:11px;width:280px;height:14px}
.htk{position:absolute;transform:translateX(-50%);font-size:12px;color:#666666;line-height:14px}.lg-t{color:#706F6F}.lg-i{display:inline-flex;align-items:center;gap:4px}.lg-b{font-weight:bold}
.sw{display:inline-block;width:14px;height:10px}
.sw.hatch{background:repeating-linear-gradient(135deg,#21515C 0 1.6px,#fff 1.6px 4px);border:1px solid #21515C;border-radius:0}
.sw.sel{background:#fff;width:9px;height:14px;border:2px solid #1A1A1A;border-radius:0}.sw.frame{background:#EDEDED;box-shadow:inset 0 0 0 1.2px #21515C}.sw.dot{width:10px;height:10px;border-radius:50%}
/* Clickable charts show a hand; anything being recalculated fades briefly (feedback, L6 p. 80) */
#heat .nsewdrag,#years .nsewdrag,#years .point{cursor:pointer!important}
[data-dash-is-loading="true"]{opacity:.55;transition:opacity .15s}
/* Panel 2: period chooser next to the question */
.c2 .pre{margin:4px 0 2px 18px;display:flex;flex-direction:column;gap:3px;align-items:flex-start}
.c2 .pre>div{display:flex;align-items:center;gap:6px}.prelbl{width:72px;color:#706F6F}
.pre .months label{padding:0 5px}
.pre{display:flex;align-items:center;gap:6px;font-size:12px;color:#666666;white-space:nowrap;padding-top:1px}
.pre .pills label{font-size:12px;padding:0 8px;line-height:1.6}

</style>
<script>document.addEventListener("click",function(e){document.querySelectorAll("details[open]").forEach(function(d){
if(!d.contains(e.target)){d.removeAttribute("open")}})});</script></head>""")

WY_HELP = ("The weather year decides when the wind blows and the sun shines. Each scenario uses the hour-by-hour "
           "pattern of 2022, 2023, 2024 or 2025, scaled up to the target year.")


def graph(id_: str) -> dcc.Graph:
    return dcc.Graph(id=id_, config=GRAPH_CONFIG, style={"height": "100%", "width": "100%"})


app.layout = html.Div(className="wrap", children=[
    html.Div(className="top", children=[
        html.Img(src=app.get_asset_url(LOGO), className="logo", alt="Energinet") if LOGO
        else html.Span("Energinet", className="partner"),
        html.Span(className="sep"),
        html.Span("Wind, solar and data centres", className="brand"),
        html.Details(className="info", children=[
            html.Summary("Sources & assumptions"),
            html.Div([
                html.H4("Definitions"),
                html.P([html.B("A deficit hour"), " is an hour with residual load (demand minus wind and solar) above zero. "
                        "The rest must come from imports, storage or power plants."]),
                html.H4("Sources"),
                html.P("Energinet, Energi Data Service (Production and Consumption - Settlement, CC BY 4.0); "
                       "Danish Energy Agency, Analysis Assumptions for Energinet (AF26 and AF25)."),
                html.H4("Assumptions"),
                html.P("Only wind and solar count as renewable production. Batteries, flexible demand such as Power-to-X "
                       "and electric boilers, and cables to other countries are not modelled. Each weather year is scaled "
                       "up to the forecast's yearly production and demand for the target year. Where a scaled hour exceeds "
                       "the installed capacity, it is capped and the extra energy is spread over the other producing hours, "
                       "so the yearly total still matches the forecast. AF25 only changes the data centres."),
                html.P("Demand keeps each weather year's hourly pattern. New kinds of demand, such as heat pumps and "
                       "electric cars, may follow a different pattern. Installed solar in DK1 West is 16.5 GW in 2030 and "
                       "17.1 GW in 2035."),
                html.P("A very large deficit means above 3,000 MW. In DK2 in 2030 the threshold is 2,000 MW, because "
                       "3,000 MW is too rare there in some weather years. Panel 2 only shows a size when it has at least "
                       f"{MIN_BASE_HOURS} hours without new data centres in every weather year."),
                html.P(WY_HELP), html.P(DC_HELP), html.P(baseline_text()), html.P(id="context-src"),
                html.P("A deficit run is deficit hours in a row, with no break. All times are Danish local time."),
                html.H4("About"),
                html.P("A student project in DS808 Visualisation at the University of Southern Denmark, made with "
                       "Energinet as partner, and not an official Energinet tool."),
            ]),
        ]),
    ]),
    *banners,
    html.Div(className="intro", children=[
        html.Div(className="qa", children=[
            # The question, written as a sentence: each choice is part of it (natural-language form).
            html.Div(className="query", children=[
                html.Div([html.Span(["In ", pills("area", [{"label": "DK1 West", "value": "DK1"},
                                                           {"label": "DK2 East", "value": "DK2"}], "DK1"),
                                     " in ", pills("ty", TARGETS, TARGETS[-1])], className="grp"),
                          " ",   # the only place the question may wrap: between the two phrases
                          html.Span(["if data centres grow as forecast in ",
                                     pills("variant", [{"label": DC_SHORT.get(v, v), "value": v} for v in DC_VARIANTS],
                                           DC_VARIANTS[0] if DC_VARIANTS else UDEN)], className="grp")]),
                html.Div(["with the weather of ", pills("wy", YEARS, YEARS[-1])]),
            ]),
            html.Div(id="story", className="story"),
            html.Div(id="context", className="context"),
        ]),
        html.Div(className="kpiwrap", children=[html.Div(className="kpis", children=[
            kpi("k-hours", "Hours in deficit"),
            kpi("k-energy", "Energy from other sources a year"),
            kpi("k-run", "Longest deficit run"),
            kpi("k-surplus", "New data centre demand a year"),
        ]),
            # One plain explanation of the hatched lines, instead of repeating it under every number
            html.Div(className="kpilegend", children=[
                html.Span(className="sw hatch", style={"marginRight": "5px", "verticalAlign": "-1px"}),
                "Hatched parts are caused by new data centres, those added after 2026. In a deficit hour, demand is "
                "higher than wind and solar, and the rest comes from imports, storage or power plants."]),
        ]),
    ]),
    html.Div(className="sheet", children=[
        html.Div(className="cell c1", children=[html.Div(id="heat-head"), graph("heat")]),
        html.Div(className="cell c3", children=[html.Div(id="dur-head"), graph("dur")]),
        html.Div(className="cell c2", children=[
            html.Div(className="hdr", children=[
                html.Div(id="det-head"),
                # All ways of choosing the period on one visible row: three buttons, or a month (all options visible)
                html.Div(className="pre", children=[
                    html.Div([html.Span("Show:", className="prelbl"),
                              dcc.RadioItems(PRESETS, "longest", id="preset", inline=True, className="pills")]),
                    html.Div([html.Span("or a month:", className="prelbl"),
                              dcc.RadioItems([{"label": m_, "value": i_ + 1} for i_, m_ in enumerate(MONTHS)], None,
                                             id="month", inline=True, className="pills months")]),
                ]),
            ]),
            html.Div(id="det-key"),
            graph("detail"),
        ]),
        html.Div(className="cell c4", children=[html.Div(id="yrs-head"), graph("years")]),
    ]),
    dcc.Store(id="period"),
])


# ---------- callbacks ----------
@app.callback(Output("story", "children"), Output("context", "children"), Output("context-src", "children"),
              Input("area", "value"), Input("wy", "value"), Input("ty", "value"), Input("variant", "value"))
def update_story(area, wy, ty, variant):
    ctx_txt = growth_context(area, wy, ty, variant)
    dc_twh = (subset(area, wy, ty, variant)["datacentre"].sum() - subset(area, wy, ty, UDEN)["datacentre"].sum()) / 1e6
    m, u = metric(area, wy, ty, variant), metric(area, wy, ty, UDEN)
    de = (m["underskudsenergi_GWh"] - u["underskudsenergi_GWh"]) / 1000
    surplus = (f" {de:.1f} TWh of their use must come from other sources. Surplus wind and solar cover the rest."
               if dc_twh > 0 else "")
    note = ("In DK2 East most hours are in deficit even without new data centres, because wind and solar are small "
            "compared with demand." if area == "DK2" else "")
    body = (ctx_txt + surplus).strip()
    src = f"In {area} in {ty} with {variant} and {wy} weather, {body[0].lower()}{body[1:]}" if body else ""
    return story(area, wy, ty, variant), note, src


def growth_context(area: str, wy: int, ty: str, variant: str) -> str:
    """B2: put data centres in proportion to all modelled demand growth from today to the target year."""
    hist = SCEN[(SCEN["omraade"] == area) & (SCEN["maalaar"] == HIST)]
    today = hist.groupby("vejraar")["forbrug"].sum().mean() / 1e6
    target = subset(area, wy, ty, variant)["forbrug"].sum() / 1e6
    dc = (subset(area, wy, ty, variant)["datacentre"].sum() - subset(area, wy, ty, UDEN)["datacentre"].sum()) / 1e6
    growth = target - today
    if growth <= 0 or dc <= 0:
        return ""
    return (f"New data centres make up {100 * dc / growth:.0f}% of all demand added by then, {dc:.1f} of "
            f"{growth:.1f} TWh, not counting Power-to-X.")


@app.callback(Output("heat", "figure"), Output("heat-head", "children"),
              Input("area", "value"), Input("wy", "value"), Input("ty", "value"), Input("variant", "value"),
              Input("period", "data"))
def update_heat(area, wy, ty, variant, period):
    return fig_heatmap(area, wy, ty, variant, period), heat_header(area, wy, ty, variant, period)


@app.callback(
    [Output(f"{k}{suf}", "children") for k in ["k-hours", "k-energy", "k-run", "k-surplus"] for suf in ["", "-d", "-u"]],
    Input("area", "value"), Input("wy", "value"), Input("ty", "value"), Input("variant", "value"),
)
def update_cards(area, wy, ty, variant):
    m = metric(area, wy, ty, variant)
    u = metric(area, wy, ty, UDEN)
    sq = lambda: html.Span(className="sw hatch", style={"marginRight": "5px", "verticalAlign": "-1px"})
    # The hatched line is the data-centre part, already included in the big number above it
    delta = lambda diff, txt: [sq(), "+" + txt] if diff > 0 else "no change"
    dh = int(m["underskudstimer"] - u["underskudstimer"])
    de = (m["underskudsenergi_GWh"] - u["underskudsenergi_GWh"]) / 1000
    dr = int(m["laengste_periode_t"] - u["laengste_periode_t"])
    # B4: data-centre growth uses X TWh a year; only part of it falls in deficit hours, the rest uses surplus power
    dc_twh = (subset(area, wy, ty, variant)["datacentre"].sum() - subset(area, wy, ty, UDEN)["datacentre"].sum()) / 1e6
    return [f"{fmt(m['underskudstimer'])} h", delta(dh, f"{fmt(abs(dh))} h"), "",
            f"{m['underskudsenergi_GWh'] / 1000:.1f} TWh", delta(round(de, 1), f"{abs(de):.1f} TWh"), "",
            f"{fmt(m['laengste_periode_t'])} h", delta(dr, f"{fmt(dr)} h"), "",
            f"{dc_twh:.1f} TWh", ([sq(), f"{de:.1f} TWh from other sources"] if dc_twh > 0 else ""), ""]


@app.callback(Output("dur", "figure"), Output("years", "figure"), Output("dur-head", "children"), Output("yrs-head", "children"),
              Input("area", "value"), Input("wy", "value"), Input("ty", "value"), Input("variant", "value"),
              Input("period", "data"))
def update_right(area, wy, ty, variant, period):
    return (fig_duration(area, wy, ty, variant, period), fig_years(area, ty, variant, wy, period),
            size_header(area, wy, ty, variant), years_header(area, ty, variant, wy))


def month_period(month: int, wy: int) -> dict:
    s = pd.Timestamp(f"{wy}-{month:02d}-01")
    return {"start": str(s), "end": str(s + pd.offsets.MonthBegin(1))}


@app.callback(
    Output("period", "data"), Output("preset", "value"), Output("month", "value"),
    Input("heat", "clickData"), Input("heat", "relayoutData"), Input("preset", "value"), Input("month", "value"),
    Input("area", "value"), Input("wy", "value"), Input("ty", "value"), Input("variant", "value"),
    State("period", "data"),
)
def set_period(click, relayout, preset, month, area, wy, ty, variant, period):
    """Returns (period, preset button, month menu). Exactly one way of choosing is shown as active at a time."""
    out = _set_period(click, relayout, preset, month, area, wy, ty, variant, period)
    return out


def _set_period(click, relayout, preset, month, area, wy, ty, variant, period):
    """The period shown in panel 2. Chosen by a preset, by clicking or dragging in panel 1. When another choice
    changes (area, year, projection, weather), a preset is recalculated; a period the user picked is kept on the
    same calendar dates, so the comparison stays the same."""
    trig = ctx.triggered_id
    prop = ctx.triggered[0]["prop_id"] if ctx.triggered else ""
    if trig == "heat" and prop == "heat.clickData" and click:
        pt = click["points"][0]
        x = pt.get("x")
        cd = pt.get("customdata")
        if isinstance(cd, list) and cd and cd[0] == "maaned" and isinstance(x, str):   # click on a month bar
            mo = pd.Timestamp(x).month
            return month_period(mo, wy), None, mo
        if "z" in pt and isinstance(x, str):                          # click on a week in the heatmap
            s = (pd.Timestamp(x) - pd.Timedelta(hours=84)).normalize()
            y1 = pd.Timestamp(f"{wy + 1}-01-01")
            e = y1 if s + pd.Timedelta(days=14) > y1 else s + pd.Timedelta(days=7)
            return {"start": str(s), "end": str(e)}, None, None
        return no_update, no_update, no_update
    if trig == "heat" and relayout:
        for k, v in relayout.items():   # drag on the time axis
            if k.endswith(".range[0]") and k.startswith("xaxis") and isinstance(v, str) and "-" in v:
                v1 = relayout.get(k.replace("[0]", "[1]"))
                s = pd.Timestamp(v).normalize()
                e = pd.Timestamp(v1).normalize() + pd.Timedelta(days=1)
                return {"start": str(s), "end": str(e)}, None, None
        if any(k.endswith(".autorange") for k in relayout):          # double-click = back to the default
            return default_period(area, wy, ty, variant), "longest", None
        return no_update, no_update, no_update
    if trig == "month" and month:
        return month_period(month, wy), None, no_update
    if trig == "preset":
        if preset is None:
            return no_update, no_update, no_update
        return preset_period(preset, area, wy, ty, variant), no_update, None
    # Another choice changed
    if month:
        return month_period(month, wy), no_update, no_update
    if preset is None and period:
        s, e = same_period(pd.Timestamp(period["start"]), pd.Timestamp(period["end"]), wy)
        return {"start": str(s), "end": str(e)}, no_update, no_update
    return preset_period(preset or "longest", area, wy, ty, variant), no_update, no_update


@app.callback(Output("wy", "value"), Input("years", "clickData"), prevent_initial_call=True)
def pick_weather_year(click):
    """Click a bar in panel 4 to show that weather year in every panel."""
    try:
        return int(click["points"][0]["customdata"][0])
    except (TypeError, KeyError, IndexError, ValueError):
        return no_update


@app.callback(Output("detail", "figure"), Output("det-head", "children"), Output("det-key", "children"),
              Input("period", "data"), Input("area", "value"), Input("wy", "value"), Input("ty", "value"), Input("variant", "value"),
              State("preset", "value"))
def update_detail(period, area, wy, ty, variant, preset):
    if not period:
        period = default_period(area, wy, ty, variant)
    return (fig_detail(area, wy, ty, variant, period), detail_header(area, wy, ty, variant, period, preset),
            detail_key(area, wy, ty, variant, period))


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=8050)
