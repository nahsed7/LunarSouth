"""Navigator (quick site/date comparison) checked against the full M1/M2 models.

    .venv/bin/python tests/test_navigator.py

The Navigator uses one Moon-centred SPICE evaluation plus a per-site rotation, so it must agree
with the per-site Skyfield topocentric geometry and with the full mission chain it summarises.
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from clps_engine import navigator as nv  # noqa: E402
from clps_engine.candidates import all_candidates, baseline_ids  # noqa: E402
from clps_engine.geometry import compute_geometry  # noqa: E402
from clps_engine.mission import run_mission  # noqa: E402

FAIL = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))
    if not ok:
        FAIL.append(name)


ALL = {s.id: s for s in all_candidates()}
sites = [ALL[k] for k in baseline_ids() if k in ALL]
start = datetime(2026, 10, 15)
DAYS = 14

print("\nA. Geometry: shared-vector rotation vs per-site Skyfield topocentric")
trs = nv.tracks(sites, start, DAYS * 24.0, 1.0)
check("one track per site, same clock", len(trs) == len(sites) and len({len(t.df) for t in trs}) == 1, f"{len(trs[0].df)} samples")
for tr in trs[:2]:
    ref = compute_geometry(tr.site, start.isoformat(), DAYS * 24.0, 60.0)
    n = min(len(ref), len(tr.df))
    d_alt = np.max(np.abs(tr.df.sun_alt.to_numpy()[:n] - ref.sun_alt.to_numpy()[:n]))
    d_az = np.max(np.abs(((tr.df.sun_az.to_numpy()[:n] - ref.sun_az.to_numpy()[:n]) + 180) % 360 - 180))
    d_ealt = np.max(np.abs(tr.df.earth_alt.to_numpy()[:n] - ref.earth_alt.to_numpy()[:n]))
    check(f"{tr.site.id}: Sun alt/az and Earth alt within 0.02°", max(d_alt, d_az, d_ealt) < 0.02,
          f"|Δsun_alt| {d_alt:.4f}°, |Δsun_az| {d_az:.4f}°, |Δearth_alt| {d_ealt:.4f}°")
    check(f"{tr.site.id}: terrain horizon from LOLA", "LOLA" in tr.horizon_src, tr.horizon_src)

print("\nB. Visibility statistics vs the full mission chain (M1 illumination, M2 DTE)")
for tr in trs[:2]:
    R = run_mission(tr.site, start.isoformat(), DAYS * 24.0, 60.0, earth_rule="centre")
    st = nv.window_stats(tr.df, 1.0)
    ds = abs(st["sunlit_pct"] - R.solar["sunlit_pct"])
    de = abs(st["earth_pct"] - R.dte["earth_visible_pct"])
    check(f"{tr.site.id}: sunlit % within 3 points of M1", ds <= 3.0, f"nav {st['sunlit_pct']:.1f}% vs M1 {R.solar['sunlit_pct']:.1f}%")
    check(f"{tr.site.id}: Earth-visible % within 3 points of M2", de <= 3.0, f"nav {st['earth_pct']:.1f}% vs M2 {R.dte['earth_visible_pct']:.1f}%")

print("\nC. Statistics, score and plain-language verdicts")
flags = np.array([1, 1, 0, 1, 1, 1, 0, 0], bool)
check("longest run counts consecutive samples", nv._longest_run(flags) == 3 and nv._longest_run(~flags) == 2)
for tr in trs:
    st = nv.window_stats(tr.df, 1.0)
    sc = nv.score(st)
    check(f"{tr.site.id}: score in 0-100 and stats consistent", 0 <= sc <= 100 and st["both_pct"] <= min(st["sunlit_pct"], st["earth_pct"]) + 1e-9,
          f"score {sc}, sunlit {st['sunlit_pct']:.0f}%, earth {st['earth_pct']:.0f}%, both {st['both_pct']:.0f}%")
best = {"sunlit_pct": 100, "earth_pct": 100, "both_pct": 100, "longest_dark_h": 0, "longest_blackout_h": 0, "max_sun_alt": 5}
worst = {"sunlit_pct": 0, "earth_pct": 0, "both_pct": 0, "longest_dark_h": 400, "longest_blackout_h": 400, "max_sun_alt": -1}
check("score bounds: perfect site 100, permanently dark/hidden site 0", nv.score(best) == 100 and nv.score(worst) == 0)
v = nv.verdict("X", best)
check("verdict grades", v["power_grade"] == "Good" and v["comms_grade"] == "Good" and nv.verdict("X", worst)["power_grade"] == "Poor")

print("\nD. Landing-date (slip) matrix")
mat = nv.landing_date_matrix(sites, start, 31, DAYS)
check("one row per site per landing date", len(mat) == 31 * len(sites), f"{len(mat)} rows")
first = mat[mat.landing == mat.landing.min()]
for tr in trs:
    a = first[first.site_id == tr.site.id].iloc[0]
    st = nv.window_stats(tr.df, 1.0)
    check(f"{tr.site.id}: day-0 row equals the direct mission window", abs(a.sunlit_pct - st["sunlit_pct"]) < 0.5 and abs(a.score - nv.score(st)) < 0.6,
          f"matrix {a.score} vs direct {nv.score(st)}")
alt = nv.best_alternatives(mat, sites[0].id, mat.landing.min())
check("best alternatives sorted by score", list(alt["dates"].score) == sorted(alt["dates"].score, reverse=True) and len(alt["sites"]) <= 3)
# Moving along a lunation must change the picture at a polar site (Sun circles the horizon monthly)
rng = mat.groupby("site_id").sunlit_pct.agg(lambda s: s.max() - s.min())
check("slip changes sunlight at some site by > 10 points", (rng > 10).any(), ", ".join(f"{k} {v:.0f}" for k, v in rng.items()))

print("\n=== " + ("PASS" if not FAIL else "FAIL") + f" ({len(FAIL)} failure(s)) ===")
sys.exit(1 if FAIL else 0)
