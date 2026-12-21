"""Streamlit front door: the 🧭 Navigator tab (quick site and date comparison).

Designed for the three audiences the challenge names: mission planners, educators and the public.
One screen, four controls, answers in plain language, every number traceable to the full models.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import navigator as nv

SUN, EARTH, HZ = "#ffd54a", "#4aa8ff", "#8a94a6"
GRADE_COLOR = {"Good": "#3ddc97", "Marginal": "#ffb74a", "Poor": "#ff6b6b"}


@st.cache_data(show_spinner=False, max_entries=64)
def _matrix(site_json: str, first_iso: str, n_dates: int, mission_days: int):
    from .sites import Site
    import json
    sites = [Site(**d) for d in json.loads(site_json)]
    return nv.landing_date_matrix(sites, datetime.fromisoformat(first_iso), n_dates, mission_days)


@st.cache_data(show_spinner=False, max_entries=64)
def _tracks(site_json: str, start_iso: str, mission_days: int):
    from .sites import Site
    import json
    sites = [Site(**d) for d in json.loads(site_json)]
    trs = nv.tracks(sites, datetime.fromisoformat(start_iso), mission_days * 24.0, 1.0)
    return [(t.site.id, t.horizon_src, t.az, t.hz, t.df) for t in trs]


def _qp_get(key, default):
    v = st.query_params.get(key)
    return default if v in (None, "") else v


def _qp_int(key, default, lo, hi):
    """Integer from a shared link, clamped to the widget's range (a hand-edited URL must not crash the tab)."""
    try:
        return min(max(int(float(_qp_get(key, default))), lo), hi)
    except (TypeError, ValueError):
        return default


def _sky_figure(name, az, hz, df, cursor_idx, plot_theme):
    """Panorama of the sky seen from the site: terrain horizon + Sun and Earth tracks."""
    order = np.argsort(az)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.r_[az[order], 360.0], y=np.r_[hz[order], hz[order][0]], fill="tozeroy",
                             fillcolor="rgba(138,148,166,.35)", line=dict(color=HZ, width=1.5), name="Terrain horizon (LOLA)",
                             hovertemplate="az %{x:.0f}°<br>terrain %{y:.2f}°<extra></extra>"))
    for body, col, flag in (("sun", SUN, "sun_up"), ("earth", EARTH, "earth_up")):
        lab = "Sun" if body == "sun" else "Earth"
        for up, op, nm in ((True, 1.0, f"{lab} visible"), (False, 0.25, f"{lab} hidden by terrain / below horizon")):
            d = df[df[flag] == up]
            fig.add_trace(go.Scattergl(x=d[f"{body}_az"], y=d[f"{body}_alt"], mode="markers",
                                       marker=dict(size=4, color=col, opacity=op), name=nm,
                                       customdata=d.time_utc.dt.strftime("%Y-%m-%d %H:%M"),
                                       hovertemplate=f"{lab} %{{customdata}} UTC<br>az %{{x:.1f}}° alt %{{y:.2f}}°<extra></extra>"))
    r = df.iloc[cursor_idx]
    for body, col, sym, lab in (("sun", SUN, "circle", "☀"), ("earth", EARTH, "circle", "🌍")):
        fig.add_trace(go.Scatter(x=[r[f"{body}_az"]], y=[r[f"{body}_alt"]], mode="markers+text", text=[lab], textposition="top center",
                                 marker=dict(size=16, color=col, line=dict(color="white", width=2), symbol=sym), showlegend=False,
                                 hoverinfo="skip"))
    lo = min(-2.0, float(np.nanmin(hz)) - 0.5, float(df.sun_alt.min()), float(df.earth_alt.min()))
    hi = max(4.0, float(np.nanmax(hz)) + 0.5, float(df.sun_alt.max()) + 0.5, float(df.earth_alt.max()) + 0.5)
    fig.update_layout(**plot_theme, height=360, title=f"Sky from {name}: what the lander's horizon sees",
                      xaxis=dict(title="Azimuth (° from north; 0 = N, 90 = E, 180 = S, 270 = W)", range=[0, 360], dtick=45),
                      yaxis=dict(title="Elevation above flat horizon (°)", range=[lo, hi], zeroline=True),
                      legend=dict(orientation="h", y=-0.28))
    return fig


def _strip_figure(rows, plot_theme):
    """Mission timeline: when each site has Sun, Earth, or both."""
    fig = go.Figure()
    for i, (name, df) in enumerate(rows):
        code = df.sun_up.astype(int) + 2 * df.earth_up.astype(int)   # 0 none, 1 sun, 2 earth, 3 both
        fig.add_trace(go.Heatmap(x=df.time_utc, y=[name], z=[code.to_numpy()], zmin=0, zmax=3, showscale=False,
                                 colorscale=[[0, "#11161f"], [0.25, "#11161f"], [0.25, "#a88a2a"], [0.5, "#a88a2a"],
                                             [0.5, "#24578f"], [0.75, "#24578f"], [0.75, "#3ddc97"], [1, "#3ddc97"]],
                                 customdata=[np.array(["dark, no Earth", "Sun only", "Earth only", "Sun + Earth"])[code]],
                                 hovertemplate="%{y}<br>%{x|%Y-%m-%d %H:%M} UTC<br>%{customdata}<extra></extra>"))
    fig.update_layout(**plot_theme, height=90 + 46 * len(rows), title="Mission timeline · green = Sun + Earth · gold = Sun only · blue = Earth only · black = neither",
                      yaxis=dict(autorange="reversed"))
    return fig


def _date_heatmap(mat, planned, plot_theme):
    pv = mat.pivot_table(index="site_name", columns="landing", values="score")
    hover = mat.assign(txt=lambda m: m.apply(lambda r: f"sunlit {r.sunlit_pct:.0f}% · Earth {r.earth_pct:.0f}%<br>"
                                                       f"longest night {r.longest_dark_h / 24:.1f} d · longest blackout {r.longest_blackout_h / 24:.1f} d", axis=1))
    ht = hover.pivot_table(index="site_name", columns="landing", values="txt", aggfunc="first").reindex(index=pv.index, columns=pv.columns)
    fig = go.Figure(go.Heatmap(x=pv.columns, y=pv.index, z=pv.values, zmin=0, zmax=100, colorscale="Viridis",
                               customdata=ht.values, colorbar=dict(title="score"),
                               hovertemplate="%{y}<br>land %{x|%Y-%m-%d}<br>score %{z:.0f}<br>%{customdata}<extra></extra>"))
    fig.add_vline(x=planned, line=dict(color="white", dash="dash"))
    fig.add_annotation(x=planned, y=1.06, yref="paper", text="planned", showarrow=False, font=dict(color="white"))
    fig.update_layout(**plot_theme, height=140 + 40 * len(pv.index),
                      title="If the launch slips: quick-look score for every landing date (same mission length, same rules)",
                      xaxis_title="Landing date (UTC)")
    return fig


def render(all_sites: dict, default_ids: list[str], plot_theme: dict):
    import json

    st.markdown("### 🧭 Navigator · compare landing sites and dates in one screen")
    st.caption("Pick sites, a landing date and a mission length. Every chart below uses the real LOLA terrain horizon of each site and "
               "JPL DE421 Sun/Earth positions. The engineering tabs (M1–M5) run the full power, battery and link models for any site picked here.")

    ids_all = list(all_sites)
    q_sites = [s for s in _qp_get("sites", ",".join(default_ids)).split(",") if s in all_sites] or default_ids
    c1, c2, c3, c4 = st.columns([3, 1.2, 1, 1])
    sel = c1.multiselect("Sites to compare (up to 6)", ids_all, default=q_sites[:6], max_selections=6, key="nav_sites",
                         format_func=lambda i: f"{all_sites[i].name} ({i})")
    try:
        q_date = min(max(date.fromisoformat(_qp_get("land", "2026-10-15")), date(2000, 1, 1)), date(2049, 6, 1))
    except ValueError:
        q_date = date(2026, 10, 15)
    land = c2.date_input("Planned landing (UTC)", q_date, min_value=date(2000, 1, 1), max_value=date(2049, 6, 1), key="nav_land")
    mdays = c3.number_input("Mission length (days)", 1, 60, _qp_int("days", 14, 1, 60), key="nav_days")
    slip = c4.number_input("Check slips up to (days)", 7, 120, _qp_int("slip", 45, 7, 120), key="nav_slip")
    if not sel:
        st.info("Choose at least one site.")
        return
    st.query_params.update({"sites": ",".join(sel), "land": land.isoformat(), "days": str(mdays), "slip": str(slip)})

    sites = [all_sites[i] for i in sel]
    sj = json.dumps([{"id": s.id, "name": s.name, "lat": s.lat, "lon": s.lon, "elev_m": s.elev_m, "source": s.source,
                      "tags": list(s.tags)} for s in sites])
    start = datetime.combine(land, time(0, 0))
    with st.spinner("Computing Sun/Earth geometry and terrain horizons…"):
        trs = _tracks(sj, start.isoformat(), int(mdays))
        mat = _matrix(sj, start.isoformat(), int(slip) + 1, int(mdays))

    # ---- verdict cards
    stats = {sid: nv.window_stats(df, 1.0) for sid, _, _, _, df in trs}
    order = sorted(stats, key=lambda k: -nv.score(stats[k]))
    cols = st.columns(len(order))
    for col, sid in zip(cols, order):
        s = all_sites[sid]
        stt = stats[sid]
        v = nv.verdict(s.name, stt)
        sc = nv.score(stt)
        col.markdown(
            f"<div style='border:1px solid #234;border-radius:10px;padding:10px 12px;min-height:250px'>"
            f"<div style='font-size:.8em;opacity:.7'>{'🏅 best for this date · ' if sid == order[0] else ''}{sid}</div>"
            f"<div style='font-weight:600'>{s.name}</div>"
            f"<div style='font-size:2em;font-weight:700'>{sc:.0f}<span style='font-size:.45em;opacity:.6'> / 100</span></div>"
            f"<div>☀ Power: <b style='color:{GRADE_COLOR[v['power_grade']]}'>{v['power_grade']}</b> · "
            f"🌍 Comms: <b style='color:{GRADE_COLOR[v['comms_grade']]}'>{v['comms_grade']}</b></div>"
            f"<div style='font-size:.85em;margin-top:6px'>{v['power']}<br>{v['comms']}<br><i>{v['both']}</i></div></div>",
            unsafe_allow_html=True)

    # ---- sky view with time cursor
    st.markdown("#### Sky view: where the Sun and Earth are, relative to the real horizon")
    a, b = st.columns([1, 3])
    sky_id = a.radio("Site", [sid for sid, *_ in trs], format_func=lambda i: all_sites[i].name, key="nav_sky")
    sid, src, az, hz, df = next(t for t in trs if t[0] == sky_id)
    k = b.slider("Time in mission (hours after landing)", 0, len(df) - 1, 0, key="nav_cursor")
    r = df.iloc[k]
    a.markdown(f"**{r.time_utc:%Y-%m-%d %H:%M} UTC**  \n"
               f"☀ Sun {r.sun_alt:+.2f}° (terrain {r.sun_hz:+.2f}°): **{'visible' if r.sun_up else 'hidden'}**  \n"
               f"🌍 Earth {r.earth_alt:+.2f}° (terrain {r.earth_hz:+.2f}°): **{'visible' if r.earth_up else 'hidden'}**")
    a.caption(f"Horizon: {src}")
    b.plotly_chart(_sky_figure(all_sites[sid].name, az, hz, df, k, plot_theme), width="stretch")
    with st.expander("How to read the sky view (for educators and the public)"):
        st.markdown(
            "- You are standing at the landing site looking all the way around (0° = north, 180° = south).\n"
            "- The grey band is the real skyline: mountains and crater rims measured by NASA's LOLA laser altimeter.\n"
            "- Gold dots are the Sun over the mission, blue dots are the Earth. Bright dots are visible, faint dots are hidden behind terrain.\n"
            "- At the south pole the Sun never climbs high. It circles the horizon once a month, so a ridge far away can cause days of darkness.\n"
            "- The Earth barely moves. It wobbles up and down a few degrees (libration), so it can sit just behind a hill for days.\n"
            "- No Sun means no solar power. No Earth means no direct radio link, so the lander must wait or use a relay satellite.")

    st.plotly_chart(_strip_figure([(all_sites[s].name, d) for s, _, _, _, d in trs], plot_theme), width="stretch")

    # ---- slip analysis
    planned = mat.landing.min()
    st.plotly_chart(_date_heatmap(mat, planned, plot_theme), width="stretch")
    best_site = order[0]
    alt = nv.best_alternatives(mat, best_site, planned)
    x1, x2 = st.columns(2)
    x1.markdown(f"**Best landing dates for {all_sites[best_site].name}** (in the next {slip} days)")
    x1.dataframe(alt["dates"].assign(landing=lambda d: d.landing.dt.strftime("%Y-%m-%d"))[
        ["landing", "score", "sunlit_pct", "earth_pct", "longest_dark_h", "longest_blackout_h"]].round(1), hide_index=True, width="stretch")
    worst = mat.groupby("site_name").score.agg(["min", "max", "mean"]).round(0).sort_values("mean", ascending=False)
    x2.markdown("**How sensitive is each site to a slip?** (score range across all checked dates)")
    x2.dataframe(worst.rename(columns={"min": "worst date", "max": "best date", "mean": "average"}), width="stretch")
    st.download_button("⬇ Download date × site table (CSV)", mat.to_csv(index=False).encode(), "navigator_dates_sites.csv")
    st.caption("Share this exact comparison: copy the browser address, it holds the sites, date, length and slip range. "
               "Score = ½ power (sunlit %, penalising long nights) + ½ comms (Earth-visible %, penalising long blackouts). "
               "Sun counted visible when > half the disk clears the terrain; Earth when its centre clears the terrain. 1 h step.")
