"""Navigator: fast, plain-language comparison of landing sites and dates.

This is the front door the challenge asks for ("compare landing sites and dates quickly,
visualizing Sun and Earth positions relative to the horizon"). It deliberately does NOT run
the full M1-M5 engineering chain. It uses:

* one SPICE (DE421 via Skyfield) evaluation of the Sun and Earth vectors in MOON_ME for the
  whole span, shared by every site (``geometry.moon_fixed_vectors``);
* a cheap topocentric rotation per site (``geometry.local_altaz_from_vectors``);
* each site's LOLA terrain horizon (``mission.horizon_mask``: pre-computed 200 km ray-cast,
  or computed live for any clicked point).

So a 4-site x 60-day scan at a 1 h step costs one ephemeris call plus a few array operations.
The full models remain in the other tabs for verification.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from . import geometry as geo
from .horizon import horizon_at
from .mission import horizon_mask
from .sites import Site

SYNODIC_DAYS = 29.530589


@dataclass
class SiteTrack:
    site: Site
    horizon_src: str
    az: np.ndarray            # horizon profile azimuths (deg)
    hz: np.ndarray            # horizon profile elevations (deg)
    df: pd.DataFrame          # time_utc, sun_alt, sun_az, earth_alt, earth_az, sun_frac, sun_hz, earth_hz, sun_up, earth_up


def _vectors(start: datetime, hours: float, step_h: float):
    stop = start + timedelta(hours=hours)
    return geo.moon_fixed_vectors(start.strftime("%Y-%m-%dT%H:%M:%S"), stop.strftime("%Y-%m-%dT%H:%M:%S"), step_h)


def tracks(sites: list[Site], start: datetime, hours: float, step_h: float = 1.0) -> list[SiteTrack]:
    """Sun/Earth altitude, azimuth and terrain-horizon visibility for each site on one shared clock."""
    t, sun, earth = _vectors(start, hours, step_h)
    out = []
    for s in sites:
        mask, src = horizon_mask(s)
        if mask is None:
            az = np.arange(0.0, 360.0, 1.0)
            hz = np.zeros_like(az)
        else:
            az, hz = np.asarray(mask[0], float), np.asarray(mask[1], float)
        g = geo.local_altaz_from_vectors(s.lat, s.lon, s.elev_m or 0.0, sun, earth)
        g.insert(0, "time_utc", pd.DatetimeIndex(t).round("min"))
        g["sun_hz"] = horizon_at((az, hz), g.sun_az.to_numpy())
        g["earth_hz"] = horizon_at((az, hz), g.earth_az.to_numpy())
        r = g.sun_radius.to_numpy()
        # Fraction of the solar disk above the local terrain horizon (linear chord approximation).
        g["sun_frac"] = np.clip((g.sun_alt - g.sun_hz + r) / (2 * r), 0.0, 1.0)
        g["sun_up"] = g.sun_frac > 0.5
        g["earth_up"] = g.earth_alt > g.earth_hz
        out.append(SiteTrack(s, src, az, hz, g))
    return out


def _longest_run(flags: np.ndarray) -> int:
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return best


def window_stats(df: pd.DataFrame, step_h: float) -> dict:
    sun = df.sun_up.to_numpy()
    earth = df.earth_up.to_numpy()
    both = sun & earth
    return {
        "sunlit_pct": 100.0 * sun.mean() if len(sun) else np.nan,
        "earth_pct": 100.0 * earth.mean() if len(earth) else np.nan,
        "both_pct": 100.0 * both.mean() if len(both) else np.nan,
        "longest_dark_h": _longest_run(~sun) * step_h,
        "longest_blackout_h": _longest_run(~earth) * step_h,
        "max_sun_alt": float(df.sun_alt.max()) if len(df) else np.nan,
    }


def score(st: dict) -> float:
    """0-100 'quick look' score: half power (sunlight, penalising long nights), half comms."""
    night_pen = min(st["longest_dark_h"] / (SYNODIC_DAYS * 12.0), 1.0)          # a full half-lunation night -> 0
    black_pen = min(st["longest_blackout_h"] / (SYNODIC_DAYS * 12.0), 1.0)
    power = 0.6 * st["sunlit_pct"] + 40.0 * (1.0 - night_pen)
    comms = 0.6 * st["earth_pct"] + 40.0 * (1.0 - black_pen)
    return round(0.5 * power + 0.5 * comms, 1)


def grade(v: float) -> str:
    return "Good" if v >= 70 else ("Marginal" if v >= 45 else "Poor")


def verdict(name: str, st: dict) -> dict:
    """Plain-language findings for planners, educators and the public."""
    p = st["sunlit_pct"]
    e = st["earth_pct"]
    dark_d = st["longest_dark_h"] / 24.0
    bo_d = st["longest_blackout_h"] / 24.0
    power = (f"Sunlit {p:.0f}% of the mission. Longest darkness {dark_d:.1f} days"
             + (" (the battery and heaters must bridge it)." if dark_d > 1 else "."))
    comms = (f"Earth above the horizon {e:.0f}% of the time. Longest gap with no direct-to-Earth link {bo_d:.1f} days"
             + (" (a relay orbiter or store-and-forward is needed)." if bo_d > 2 else "."))
    both = f"Sun and Earth both up {st['both_pct']:.0f}% of the time: the window for powered operations with live downlink."
    return {"site": name, "power": power, "comms": comms, "both": both,
            "power_grade": grade(0.6 * p + 40 * (1 - min(dark_d / 14.765, 1))),
            "comms_grade": grade(0.6 * e + 40 * (1 - min(bo_d / 14.765, 1)))}


def landing_date_matrix(sites: list[Site], first: datetime, n_dates: int, mission_days: float,
                        date_step_days: float = 1.0, step_h: float = 1.0) -> pd.DataFrame:
    """For each site and each candidate landing date: statistics of the mission that would follow.

    This answers the challenge's 'launch slipped' question: the same site on other dates,
    and other sites on the same date, all on identical assumptions.
    """
    span_h = (n_dates - 1) * date_step_days * 24.0 + mission_days * 24.0
    trs = tracks(sites, first, span_h, step_h)
    win = int(round(mission_days * 24.0 / step_h))
    rows = []
    for tr in trs:
        df = tr.df
        for i in range(n_dates):
            i0 = int(round(i * date_step_days * 24.0 / step_h))
            seg = df.iloc[i0:i0 + win]
            if len(seg) < win * 0.95:
                break
            st = window_stats(seg, step_h)
            st.update(site_id=tr.site.id, site_name=tr.site.name, landing=df.time_utc.iloc[i0], score=score(st))
            rows.append(st)
    return pd.DataFrame(rows)


def best_alternatives(mat: pd.DataFrame, site_id: str, planned: pd.Timestamp, k: int = 3) -> dict:
    """Best other dates for the planned site, and best other sites on the planned date."""
    same_site = mat[mat.site_id == site_id].sort_values("score", ascending=False).head(k)
    on_date = mat[mat.landing == planned].sort_values("score", ascending=False).head(k)
    return {"dates": same_site, "sites": on_date}
