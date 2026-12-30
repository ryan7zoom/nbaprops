#!/usr/bin/env python3
"""PRA (Points + Rebounds + Assists) main-line singles model & strict walk-forward backtester.

Pure Python standard library (zero external ML dependencies).
Reuses the exact leak-free chronological walk-forward framework and math helpers
from scripts/pts_model.py.

Honesty guard:
  DraftKings/FanDuel PRA closing-line logging in scripts/lines.py starts fresh, so
  this script will NOT fabricate market edge before enough closing lines exist.
  Once >= MIN_DAYS (15) and >= MIN_ROWS (300) matched PRA closing lines are stored
  in data/lines_history.csv, --backtest and --predict automatically switch to the
  market-anchored residual logistic regression and evaluate against the closing line.

Usage:
  python3 scripts/pra_model.py --backtest
  python3 scripts/pra_model.py --predict
  python3 scripts/pra_model.py --grade
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pts_model as pm  # noqa: E402
from grade_lines import dec, fair_power, norm  # noqa: E402

DATA = Path("data")
GAMES_CSV = DATA / "player_games.csv"
LINES_CSV = DATA / "lines_history.csv"
LINES_LATEST = DATA / "lines_latest.json"
INJ_OFFICIAL_LATEST = DATA / "injuries_official_latest.csv"
SCHEDULE_CSV = DATA / "schedule.csv"
OUT_REPORT = DATA / "pra_backtest.json"
OUT_PICKS = DATA / "pra_picks_latest.json"
PICKS_LOG = DATA / "pra_picks_log.csv"
OUT_GRADE = DATA / "pra_grade.json"

MIN_DAYS = 15
MIN_ROWS = 300

# Same structural feature family proven on PTS, tailored to PRA
LIVE_FEATS = ["logit_mkt", "f_usg_l5_l20", "f_missing_pra", "f_blowout_star", "f_miss_x_starter"]
LIVE_L2 = 50.0
LIVE_MODEL_NAME = "PRA: Market + f_usg_l5_l20 + f_missing_pra + f_blowout_star + f_miss_x_starter"
LOG_COLS = [
    "logged_utc", "game_date", "team", "player", "line", "side",
    "price", "book", "model_p", "mkt_p", "ev", "usg_trend", "model",
]

# Empirical Bayes constants for PRA per minute (validated on 2025-26 -> 2026-27 box scores)
PRIOR_MIN_SEASON = 0.30
EB_K_MIN = 250.0
LEAGUE_PRAPM = 0.72
EWMA_ALPHA = 0.20
DEF_K_GAMES = 15.0


def load_lines_pra() -> dict[tuple[str, str, str], dict]:
    """Load PRA closing lines keyed by (game_date, team, norm_player)."""
    snaps: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    if not LINES_CSV.exists():
        return {}
    with open(LINES_CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("market") != "pra":
                continue
            try:
                line = float(r["line"])
                if line == int(line):
                    continue
                op = float(r["over_price"])
                up = float(r["under_price"])
                o_dec = dec(op)
                u_dec = dec(up)
                fair_o = fair_power(op, up)
            except (ValueError, TypeError, ZeroDivisionError):
                continue
            k = (r["game_date"], r["team"], norm(r["player"]))
            snaps[k].append({
                "ts": r["fetched_utc"],
                "game_date": r["game_date"],
                "team": r["team"],
                "opp": r["opp"],
                "player": r["player"],
                "player_norm": norm(r["player"]),
                "book": r["book"],
                "line": line,
                "over_price": op,
                "under_price": up,
                "o_dec": o_dec,
                "u_dec": u_dec,
                "fair_o": fair_o,
            })

    out = {}
    for k, lst in snaps.items():
        lst.sort(key=lambda x: x["ts"])
        open_ts = lst[0]["ts"]
        close_ts = lst[-1]["ts"]
        open_rows = [x for x in lst if x["ts"] == open_ts]
        close_rows = [x for x in lst if x["ts"] == close_ts]
        close_line = close_rows[-1]["line"]
        same_line_close = [x for x in close_rows if x["line"] == close_line]
        if not same_line_close:
            continue
        best_pair = min(same_line_close, key=lambda x: 1.0 / x["o_dec"] + 1.0 / x["u_dec"])
        best_o = max(same_line_close, key=lambda x: x["o_dec"])
        best_u = max(same_line_close, key=lambda x: x["u_dec"])
        line_move = close_line - open_rows[0]["line"]
        fair_move = (best_pair["fair_o"] - open_rows[0]["fair_o"]) if line_move == 0 else 0.0
        by_book = {x["book"]: x["fair_o"] for x in same_line_close}
        dk_minus_fd = (by_book["draftkings"] - by_book["fanduel"]) if ("draftkings" in by_book and "fanduel" in by_book) else 0.0
        out[k] = {
            "game_date": best_pair["game_date"],
            "team": best_pair["team"],
            "opp": best_pair["opp"],
            "player": best_pair["player"],
            "player_norm": best_pair["player_norm"],
            "line": close_line,
            "o_dec": best_o["o_dec"],
            "u_dec": best_u["u_dec"],
            "over_price": best_o["over_price"],
            "under_price": best_u["under_price"],
            "fair_o": best_pair["fair_o"],
            "line_move": line_move,
            "fair_move": fair_move,
            "dk_minus_fd": dk_minus_fd,
            "close_ts": close_ts,
        }
    return out


def build_dataset(lines_map: dict[tuple[str, str, str], dict]) -> list[dict]:
    """Chronologically walk player_games.csv, building strictly leak-free PRA features before updating state."""
    if not lines_map:
        return []
    inj_out = pm.load_injuries_out(include_latest=False)
    by_date: dict[str, list[dict]] = defaultdict(list)
    with open(GAMES_CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["season_type"] not in ("2", "3", "5"):
                continue
            by_date[r["game_date_et"]].append(r)

    p_hist = defaultdict(lambda: deque(maxlen=25))  # (pra, min, fga, fta, starter)
    p_szn: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0.0])  # g, min, pra, fga, fta
    p_last_szn: dict[str, list[float]] = {}
    p_ewma_pra: dict[str, float] = {}
    p_ewma_min: dict[str, float] = {}
    team_last_date: dict[str, str] = {}

    opp_def_act: dict[str, float] = defaultdict(float)
    opp_def_exp: dict[str, float] = defaultdict(float)
    opp_def_games: dict[str, set] = defaultdict(set)
    team_pts_hist = defaultdict(lambda: deque(maxlen=15))
    opp_pts_hist = defaultdict(lambda: deque(maxlen=15))
    team_margin_hist = defaultdict(lambda: deque(maxlen=15))

    cur_season: str | None = None
    dataset: list[dict] = []

    for gdate in sorted(by_date.keys()):
        day_rows = by_date[gdate]
        season_y = day_rows[0]["season_year"]
        if cur_season is not None and season_y != cur_season:
            for (pn, sy), vals in list(p_szn.items()):
                if sy == cur_season and vals[1] >= 100.0:
                    p_last_szn[pn] = list(vals)
            for t in list(opp_def_act.keys()):
                opp_def_act[t] *= 0.25
                opp_def_exp[t] *= 0.25
                opp_def_games[t] = set()
        cur_season = season_y

        for r in day_rows:
            if r["dnp"] == "1":
                continue
            try:
                actual_min = float(r["min"] or 0)
                actual_pts = float(r["pts"] or 0)
                actual_reb = float(r["reb"] or 0)
                actual_ast = float(r["ast"] or 0)
            except ValueError:
                continue
            if actual_min <= 0:
                continue
            actual_pra = actual_pts + actual_reb + actual_ast
            pn = norm(r["player"])
            ln = lines_map.get((gdate, r["team"], pn))
            if ln is None:
                continue
            line = ln["line"]
            if actual_pra == line:
                continue
            hist = list(p_hist[pn])
            if len(hist) < 3:
                continue

            szn = p_szn[(pn, season_y)]
            last_szn = p_last_szn.get(pn)
            prior_min = last_szn[1] * PRIOR_MIN_SEASON if last_szn else 0.0
            prior_pra = last_szn[2] * PRIOR_MIN_SEASON if last_szn else 0.0
            prapm_eb = (szn[2] + prior_pra + EB_K_MIN * LEAGUE_PRAPM) / (szn[1] + prior_min + EB_K_MIN)

            l3, l5, l10, l20 = hist[-3:], hist[-5:], hist[-10:], hist[-20:]
            pra_l5 = sum(x[0] for x in l5) / len(l5)
            pra_l10 = sum(x[0] for x in l10) / len(l10)
            min_l3 = sum(x[1] for x in l3) / len(l3)
            min_l10 = sum(x[1] for x in l10) / len(l10)
            min_szn = (szn[1] / szn[0]) if szn[0] >= 1 else min_l10
            ewma_min = p_ewma_min.get(pn, min_l10)
            l5_prapm = sum(x[0] for x in l5) / max(sum(x[1] for x in l5), 1.0)

            opp = r["opp"]
            team = r["team"]
            ng_opp = len(opp_def_games[opp])
            if opp_def_exp[opp] > 100.0:
                raw_def = opp_def_act[opp] / opp_def_exp[opp]
                opp_def = (raw_def * ng_opp + DEF_K_GAMES) / (ng_opp + DEF_K_GAMES)
            else:
                opp_def = 1.0
            opp_def = min(max(opp_def, 0.90), 1.10)

            proj_min = 0.50 * ewma_min + 0.30 * min_l10 + 0.20 * min_szn
            proj_pra = proj_min * (0.78 * prapm_eb + 0.22 * l5_prapm) * opp_def

            def usg(sub):
                tm = sum(x[1] for x in sub)
                return sum(x[2] + 0.44 * x[3] for x in sub) / tm if tm > 0 else 0.0

            f_usg_l5_l20 = usg(l5) - usg(l20)
            missing_pra = 0.0
            for t_pn in inj_out.get((gdate, team), ()):
                if t_pn == pn:
                    continue
                t_szn = p_szn.get((t_pn, season_y))
                if t_szn and t_szn[0] >= 3 and t_szn[1] >= 30:
                    missing_pra += t_szn[2] / t_szn[0]

            starter_l5 = sum(x[4] for x in l5) / len(l5)
            t_mgn = (sum(team_margin_hist[team]) / len(team_margin_hist[team])) if team_margin_hist[team] else 0.0
            o_mgn = (sum(team_margin_hist[opp]) / len(team_margin_hist[opp])) if team_margin_hist[opp] else 0.0
            f_blowout_star = abs(t_mgn - o_mgn) * starter_l5
            f_miss_x_starter = missing_pra * starter_l5

            opp_pa = (sum(opp_pts_hist[opp]) / len(opp_pts_hist[opp])) if opp_pts_hist[opp] else 113.0
            team_pf = (sum(team_pts_hist[team]) / len(team_pts_hist[team])) if team_pts_hist[team] else 113.0
            t_last = team_last_date.get(team)
            days_rest = min(pm._days_between(t_last, gdate), 5) if t_last else 2
            b2b = 1.0 if days_rest == 1 else 0.0
            home = 1.0 if r["home"] == "1" else 0.0

            dataset.append({
                "game_date": gdate,
                "team": team,
                "opp": opp,
                "player": ln["player"],
                "line": line,
                "actual_pra": actual_pra,
                "over_won": 1.0 if actual_pra > line else 0.0,
                "fair_o": ln["fair_o"],
                "logit_mkt": pm.logit(ln["fair_o"]),
                "o_dec": ln["o_dec"],
                "u_dec": ln["u_dec"],
                "proj_pra": round(proj_pra, 2),
                "f_proj_diff": proj_pra - line,
                "f_l5_diff": pra_l5 - line,
                "f_l10_diff": pra_l10 - line,
                "f_min_trend": min_l3 - min_l10,
                "f_usg_l5_l20": f_usg_l5_l20,
                "f_missing_pra": missing_pra,
                "f_blowout_star": f_blowout_star,
                "f_miss_x_starter": f_miss_x_starter,
                "f_opp_def": opp_def - 1.0,
                "f_env": (opp_pa + team_pf - 226.0) / 10.0,
                "f_b2b": b2b,
                "f_home": home,
                "f_starter_l5": starter_l5,
                "f_line_move": ln["line_move"],
                "f_fair_move": ln["fair_move"],
                "f_dk_fd": ln["dk_minus_fd"],
            })

        team_totals_today: dict[tuple[str, str], float] = defaultdict(float)
        for r in day_rows:
            if r["dnp"] == "1":
                continue
            try:
                mn = float(r["min"] or 0)
                pts = float(r["pts"] or 0)
                reb = float(r["reb"] or 0)
                ast = float(r["ast"] or 0)
                fga = float(r["fga"] or 0)
                fta = float(r["fta"] or 0)
            except ValueError:
                continue
            if mn <= 0:
                continue
            pra = pts + reb + ast
            pn = norm(r["player"])
            st = 1.0 if r.get("starter") == "1" else 0.0
            team = r["team"]
            opp = r["opp"]
            szn = p_szn[(pn, season_y)]
            last_szn = p_last_szn.get(pn)
            p_min = last_szn[1] * PRIOR_MIN_SEASON if last_szn else 0.0
            p_pra = last_szn[2] * PRIOR_MIN_SEASON if last_szn else 0.0
            prior_r = (szn[2] + p_pra + EB_K_MIN * LEAGUE_PRAPM) / (szn[1] + p_min + EB_K_MIN)
            opp_def_act[opp] += pra
            opp_def_exp[opp] += prior_r * mn
            opp_def_games[opp].add(r["event_id"])

            p_hist[pn].append((pra, mn, fga, fta, st))
            szn[0] += 1.0
            szn[1] += mn
            szn[2] += pra
            szn[3] += fga
            szn[4] += fta
            p_ewma_pra[pn] = EWMA_ALPHA * pra + (1.0 - EWMA_ALPHA) * p_ewma_pra[pn] if pn in p_ewma_pra else pra
            p_ewma_min[pn] = EWMA_ALPHA * mn + (1.0 - EWMA_ALPHA) * p_ewma_min[pn] if pn in p_ewma_min else mn
            team_last_date[team] = gdate
            team_totals_today[(team, opp)] += pts

        for (t, o), pts in team_totals_today.items():
            if pts >= 70:
                team_pts_hist[t].append(pts)
                opp_pts_hist[o].append(pts)
                team_margin_hist[t].append(pts - team_totals_today.get((o, t), pts))

    return dataset


def run_backtest() -> int:
    print("Loading PRA closing lines...")
    lines_map = load_lines_pra()
    ds = build_dataset(lines_map)
    days = sorted({r["game_date"] for r in ds})
    if len(days) < MIN_DAYS or len(ds) < MIN_ROWS:
        report = {
            "ready": False,
            "days_collected": len(days),
            "days_required": MIN_DAYS,
            "rows_collected": len(ds),
            "rows_required": MIN_ROWS,
            "lines_in_history": len(lines_map),
            "note": (
                "PRA closing-line collection is active in scripts/lines.py. "
                "Market-anchored walk-forward backtest unlocks automatically once enough closing lines accumulate."
            ),
        }
        OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Collecting PRA closing lines: {len(days)}/{MIN_DAYS} days, {len(ds)}/{MIN_ROWS} matched rows.")
        print(f"Saved status -> {OUT_REPORT}")
        return 0

    over_rate = sum(r["over_won"] for r in ds) / len(ds)
    split_day = days[int(len(days) * 0.40)]
    te_rows = [r for r in ds if r["game_date"] >= split_day]
    ys = [r["over_won"] for r in te_rows]
    mkt_sc = pm.score_probs([r["fair_o"] for r in te_rows], ys)
    print(f"Matched PRA rows: {len(ds)} across {len(days)} days ({days[0]} -> {days[-1]}), Over rate={over_rate:.3%}")
    print(f"OOS window: {split_day} -> {days[-1]} ({len(te_rows)} rows), Market closing LL={mkt_sc['logloss']:.5f}")

    results = {"1. Market de-vigged (closing)": {"score": mkt_sc}}
    models = [
        ("2. Market + intercept", ["logit_mkt"], 10.0),
        ("3. Mkt+miss_pra", ["logit_mkt", "f_missing_pra"], 50.0),
        ("4. Mkt+usg+miss_pra", ["logit_mkt", "f_usg_l5_l20", "f_missing_pra"], 50.0),
        ("5. Mkt+usg+miss+blow", ["logit_mkt", "f_usg_l5_l20", "f_missing_pra", "f_blowout_star"], 50.0),
        ("6. Mkt+usg+miss+blow+m*st(LIVE)", LIVE_FEATS, LIVE_L2),
    ]
    for label, feats, l2 in models:
        er, ep = pm.walk_forward_eval(ds, feats, l2=l2, warmup_frac=0.40)
        sc = pm.score_probs(ep, [r["over_won"] for r in er])
        r0 = pm.simulate_roi(er, ep, min_ev=0.0)
        r3 = pm.simulate_roi(er, ep, min_ev=0.03)
        r5 = pm.simulate_roi(er, ep, min_ev=0.05)
        print(f"  {label:<34} LL={sc['logloss']:.5f}  EV>0%: {r0['bets']:4d} ROI={str(r0['roi']):>7}  "
              f"EV>3%: {r3['bets']:4d} ROI={str(r3['roi']):>7}  EV>5%: {r5['bets']:4d} ROI={str(r5['roi']):>7}")
        results[label] = {"score": sc, "ev_0": r0, "ev_3": r3, "ev_5": r5}

    base_ll = results["2. Market + intercept"]["score"]["logloss"]
    abl_feats = [
        "f_missing_pra", "f_miss_x_starter", "f_blowout_star", "f_usg_l5_l20",
        "f_opp_def", "f_env", "f_b2b", "f_home", "f_min_trend", "f_proj_diff",
        "f_l5_diff", "f_l10_diff", "f_line_move", "f_fair_move", "f_dk_fd",
    ]
    ablations = []
    for f in abl_feats:
        er, ep = pm.walk_forward_eval(ds, ["logit_mkt", f], l2=50.0, warmup_frac=0.40)
        sc = pm.score_probs(ep, [r["over_won"] for r in er])
        ablations.append((sc["logloss"] - base_ll, f, sc["logloss"]))
    ablations.sort()

    best_name = min((k for k in results if not k.startswith("1.")), key=lambda k: results[k]["score"]["logloss"])
    best_ll = results[best_name]["score"]["logloss"]
    report = {
        "ready": True,
        "total_matched_rows": len(ds),
        "days": len(days),
        "date_range": [days[0], days[-1]],
        "oos_start": split_day,
        "oos_rows": len(te_rows),
        "overall_over_rate": round(over_rate, 4),
        "market_closing_logloss": mkt_sc["logloss"],
        "best_model": best_name,
        "best_model_logloss": best_ll,
        "beats_closing_market_logloss": best_ll < mkt_sc["logloss"],
        "models": results,
        "feature_ablation": [{"feature": f, "logloss": ll, "delta_vs_mkt_intercept": round(d, 5)} for d, f, ll in ablations],
    }
    OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"VERDICT: Best='{best_name}' (LL={best_ll:.5f} vs market={mkt_sc['logloss']:.5f}) -> Beats market? {'YES' if best_ll < mkt_sc['logloss'] else 'NO'}")
    return 0


def _log_picks(qualified: list[dict], logged_utc: str) -> int:
    seen: set[tuple[str, str, str]] = set()
    exists = PICKS_LOG.exists()
    if exists:
        with open(PICKS_LOG, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                seen.add((r.get("game_date", ""), r.get("team", ""), norm(r.get("player", ""))))
    added = 0
    DATA.mkdir(exist_ok=True)
    with open(PICKS_LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if not exists:
            w.writerow(LOG_COLS)
        for r in qualified:
            iso = pm._to_iso_date(r.get("date", ""))
            key = (iso, r.get("team", ""), norm(r.get("player", "")))
            if not iso or key in seen:
                continue
            seen.add(key)
            w.writerow([
                logged_utc, iso, r["team"], r["player"], r["line"], r["side"],
                r["price"], r["book"], r["model_p"], r["mkt_p"], r["ev"],
                r["usg_trend"], LIVE_MODEL_NAME,
            ])
            added += 1
    return added


def run_predict() -> int:
    lines_map = load_lines_pra()
    ds = build_dataset(lines_map)
    days = sorted({r["game_date"] for r in ds})
    model_ready = len(days) >= MIN_DAYS and len(ds) >= MIN_ROWS

    w = means = stds = None
    if model_ready:
        xs_tr = [[1.0] + [r[f] for f in LIVE_FEATS] for r in ds]
        ys_tr = [r["over_won"] for r in ds]
        means, stds = pm.fit_standardizer(xs_tr)
        w = pm.fit_logreg(pm.apply_standardizer(xs_tr, means, stds), ys_tr, l2=LIVE_L2)

    if not LINES_LATEST.exists():
        return 0
    latest = json.loads(LINES_LATEST.read_text(encoding="utf-8"))
    today_et = datetime.now(ZoneInfo("America/New_York")).date().isoformat()
    players = [p for p in latest.get("players", []) if pm._to_iso_date(p.get("d", "")) >= today_et and isinstance(p.get("pra"), dict) and p["pra"].get("m")]
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    if not players:
        msg = (
            "## NBA PRA Singles — Collecting Closing Lines\n\n"
            f"> Status: **{len(days)}/{MIN_DAYS} days** ({len(ds)}/{MIN_ROWS} matched rows). "
            "No upcoming PRA main lines in `data/lines_latest.json` yet; `scripts/lines.py` will collect them on the next refresh.\n"
        )
        print(msg)
        OUT_PICKS.write_text(json.dumps({
            "updated_utc": now_utc, "model_ready": model_ready,
            "days_collected": len(days), "rows_collected": len(ds), "picks": [], "top": [],
        }, indent=2), encoding="utf-8")
        return 0

    # Build quick lookup for prior usage, missing teammate PRA, starter_l5, margins
    inj_out = pm.load_injuries_out(include_latest=True)
    opp_map: dict[tuple[str, str], str] = {}
    if SCHEDULE_CSV.exists():
        with open(SCHEDULE_CSV, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                gd, hm, aw = (r.get("game_date_et") or "").strip(), (r.get("home") or "").strip(), (r.get("away") or "").strip()
                if gd and hm and aw:
                    opp_map[(gd, hm)] = aw
                    opp_map[(gd, aw)] = hm

    p_hist = defaultdict(lambda: deque(maxlen=25))
    p_szn = defaultdict(lambda: [0.0, 0.0, 0.0])  # g, min, pra
    team_margin_hist = defaultdict(lambda: deque(maxlen=15))
    by_game_pts: dict[tuple[str, str, str], float] = defaultdict(float)
    latest_sy = None
    with open(GAMES_CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["season_type"] not in ("2", "3", "5") or r["dnp"] == "1":
                continue
            try:
                mn = float(r["min"] or 0)
                if mn <= 0:
                    continue
                pts = float(r["pts"] or 0)
                reb = float(r["reb"] or 0)
                ast = float(r["ast"] or 0)
                fga = float(r["fga"] or 0)
                fta = float(r["fta"] or 0)
            except ValueError:
                continue
            pn = norm(r["player"])
            sy = r["season_year"]
            st = 1.0 if r.get("starter") == "1" else 0.0
            p_hist[pn].append((pts + reb + ast, mn, fga, fta, st))
            s = p_szn[(pn, sy)]
            s[0] += 1.0
            s[1] += mn
            s[2] += pts + reb + ast
            by_game_pts[(r["game_date_et"], r["team"], r["opp"])] += pts
            if latest_sy is None or sy > latest_sy:
                latest_sy = sy

    for (gd, tm, op), pts in sorted(by_game_pts.items()):
        if pts >= 70:
            team_margin_hist[tm].append(pts - by_game_pts.get((gd, op, tm), pts))

    picks = []
    for p in players:
        parsed = []
        for row in p["pra"].get("m") or []:
            try:
                book, line, op, up = row[0], float(row[1]), float(row[2]), float(row[3])
                if line == int(line):
                    continue
                parsed.append((book, line, op, up, dec(op), dec(up)))
            except (ValueError, TypeError, IndexError):
                continue
        if not parsed:
            continue
        best_pair = min(parsed, key=lambda x: 1.0 / x[4] + 1.0 / x[5])
        _, line, _, _, _, _ = best_pair
        same = [x for x in parsed if x[1] == line]
        best_o = max(same, key=lambda x: x[4])
        best_u = max(same, key=lambda x: x[5])
        fair_o = fair_power(best_pair[2], best_pair[3])

        pn = norm(p.get("n", ""))
        team = p.get("t", "")
        iso_date = pm._to_iso_date(p.get("d", ""))
        hist = list(p_hist.get(pn, []))
        l5, l10, l20 = hist[-5:], hist[-10:], hist[-20:]
        if len(l5) >= 3:
            usg_l5 = sum(x[2] + 0.44 * x[3] for x in l5) / max(sum(x[1] for x in l5), 1.0)
            usg_l20 = sum(x[2] + 0.44 * x[3] for x in l20) / max(sum(x[1] for x in l20), 1.0)
            starter_l5 = sum(x[4] for x in l5) / len(l5)
            pra_l10 = sum(x[0] for x in l10) / len(l10)
        else:
            usg_l5 = usg_l20 = starter_l5 = pra_l10 = 0.0
        f_usg_l5_l20 = usg_l5 - usg_l20

        missing_pra = 0.0
        for t_pn in inj_out.get((iso_date, team), ()):
            if t_pn == pn:
                continue
            t_szn = p_szn.get((t_pn, latest_sy))
            if t_szn and t_szn[0] >= 3 and t_szn[1] >= 30:
                missing_pra += t_szn[2] / t_szn[0]

        opp = opp_map.get((iso_date, team), "")
        if opp and team_margin_hist[team] and team_margin_hist[opp]:
            f_blowout_star = abs(sum(team_margin_hist[team]) / len(team_margin_hist[team]) - sum(team_margin_hist[opp]) / len(team_margin_hist[opp])) * starter_l5
        else:
            f_blowout_star = 0.0
        f_miss_x_starter = missing_pra * starter_l5

        rec = {
            "date": p.get("d", ""),
            "iso_date": iso_date,
            "player": p.get("n", ""),
            "team": team,
            "opp": opp,
            "line": line,
            "pra_l10": round(pra_l10, 1),
            "usg_trend": round(f_usg_l5_l20, 4),
            "missing_pra": round(missing_pra, 1),
            "blowout_star": round(f_blowout_star, 1),
            "miss_x_starter": round(f_miss_x_starter, 1),
        }
        if model_ready and w is not None and means is not None and stds is not None:
            x = [1.0, pm.logit(fair_o), f_usg_l5_l20, missing_pra, f_blowout_star, f_miss_x_starter]
            xs = pm.apply_standardizer([x], means, stds)[0]
            p_over = pm.sigmoid(sum(wi * xi for wi, xi in zip(w, xs)))
            ev_o = p_over * best_o[4] - 1.0
            ev_u = (1.0 - p_over) * best_u[5] - 1.0
            if ev_o >= ev_u:
                side, price, book, prob, ev = "OVER", best_o[2], best_o[0], p_over, ev_o
            else:
                side, price, book, prob, ev = "UNDER", best_u[3], best_u[0], 1.0 - p_over, ev_u
            rec.update({
                "side": side, "price": int(round(price)), "book": book,
                "model_p": round(prob, 4),
                "mkt_p": round(fair_o if side == "OVER" else 1.0 - fair_o, 4),
                "ev": round(ev, 4),
            })
        else:
            rec.update({
                "side": "COLLECTING",
                "over_price": int(round(best_o[2])), "under_price": int(round(best_u[3])),
                "book": best_pair[0],
                "mkt_over_p": round(fair_o, 4),
                "ev": None,
            })
        picks.append(rec)

    if model_ready:
        picks.sort(key=lambda r: (-r["model_p"], -r["ev"]))
        qualified = [r for r in picks if r["ev"] >= 0.01]
        top = qualified[:15]
        logged_new = _log_picks(qualified, now_utc)
        updated_gmt8 = datetime.now(pm.GMT8).strftime("%Y-%m-%d %H:%M GMT+8")
        md = ["", f"## Today's Top NBA PRA Picks ({updated_gmt8})", ""]
        if not top:
            md.append("_No PRA picks met the minimum edge threshold today._")
        else:
            md.append("| Player | Team | PRA Line | Bet | Odds (Book) | Our Win Chance | Sportsbook Chance | Expected Profit | Missing PRA |")
            md.append("|---|---|---:|---|---:|---:|---:|---:|---:|")
            for r in top:
                md.append(f"| {r['player']} | {r['team']} | {r['line']:g} | **{r['side']}** | {dec(r['price']):.2f} ({r['book']}) | {r['model_p']:.1%} | {r['mkt_p']:.1%} | {r['ev']:+.1%} | {r['missing_pra']:.1f} |")
    else:
        picks.sort(key=lambda r: -r["missing_pra"])
        top = picks[:15]
        logged_new = 0
        md = [
            "",
            "## NBA PRA — Collecting Closing Lines (Not Yet Validated)",
            "",
            f"> Logged **{len(players)} PRA lines** today (`{len(days)}/{MIN_DAYS}` days, `{len(ds)}/{MIN_ROWS}` matched rows).",
            "> Market-anchored PRA EV picks unlock automatically once enough closing lines accumulate in `data/lines_history.csv`.",
            "",
        ]

    OUT_PICKS.write_text(json.dumps({
        "updated_utc": now_utc, "model_ready": model_ready,
        "days_collected": len(days), "rows_collected": len(ds),
        "logged_new": logged_new, "picks": picks, "top": top,
    }, indent=2), encoding="utf-8")

    text = "\n".join(md) + "\n"
    print(text)
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as sf:
            sf.write(text)
    return 0


def run_grade() -> int:
    if not PICKS_LOG.exists():
        OUT_GRADE.write_text(json.dumps({
            "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "total": 0, "wins": 0, "losses": 0, "pushes": 0, "dnp": 0, "pending": 0,
            "win_rate": None, "units": 0.0, "roi": None, "picks": [],
        }, indent=2), encoding="utf-8")
        print("No PRA picks logged yet; nothing to grade.")
        return 0

    with open(PICKS_LOG, newline="", encoding="utf-8") as f:
        logged = list(csv.DictReader(f))

    box: dict[tuple[str, str, str], dict] = {}
    with open(GAMES_CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (r.get("game_date_et", ""), r.get("team", ""), norm(r.get("player", "")))
            try:
                mn = float(r.get("min") or 0)
                pra = float(r.get("pts") or 0) + float(r.get("reb") or 0) + float(r.get("ast") or 0)
            except ValueError:
                mn, pra = 0.0, 0.0
            box[key] = {"dnp": r.get("dnp") == "1" or mn <= 0.0, "pra": pra}

    closing = load_lines_pra()
    wins = losses = pushes = dnp_n = pending = 0
    units = 0.0
    graded = []
    for r in logged:
        gd = pm._to_iso_date(r.get("game_date", ""))
        team, player, side = r.get("team", ""), r.get("player", ""), r.get("side", "").upper()
        try:
            line, price = float(r["line"]), float(r["price"])
            pick_dec = dec(price)
        except (KeyError, ValueError, TypeError):
            continue
        key = (gd, team, norm(player))
        b = box.get(key)
        cl = closing.get(key)
        actual_pra = profit = None
        if b is None:
            status = "PENDING"
            pending += 1
        elif b["dnp"]:
            status = "DNP"
            dnp_n += 1
        else:
            actual_pra = b["pra"]
            if actual_pra == line:
                status = "PUSH"
                pushes += 1
                profit = 0.0
            elif (side == "OVER" and actual_pra > line) or (side == "UNDER" and actual_pra < line):
                status = "WIN"
                wins += 1
                profit = pick_dec - 1.0
                units += profit
            else:
                status = "LOSS"
                losses += 1
                profit = -1.0
                units -= 1.0
        graded.append({
            "game_date": gd, "team": team, "player": player, "line": line,
            "side": side, "price": int(round(price)), "actual_pra": actual_pra,
            "status": status, "units": round(profit, 3) if profit is not None else None,
            "close_line": cl["line"] if cl else None,
        })

    decided = wins + losses
    graded_n = decided + pushes
    OUT_GRADE.write_text(json.dumps({
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total": len(graded), "wins": wins, "losses": losses, "pushes": pushes,
        "dnp": dnp_n, "pending": pending,
        "win_rate": round(wins / decided, 4) if decided else None,
        "units": round(units, 2),
        "roi": round(units / graded_n, 4) if graded_n else None,
        "picks": graded,
    }, indent=2), encoding="utf-8")
    print(f"PRA graded: {wins}-{losses}-{pushes} ({pending} pending, {units:+.2f}u)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--predict", action="store_true")
    ap.add_argument("--grade", action="store_true")
    args = ap.parse_args()
    if args.grade:
        return run_grade()
    if args.predict:
        return run_predict()
    return run_backtest()


if __name__ == "__main__":
    raise SystemExit(main())
