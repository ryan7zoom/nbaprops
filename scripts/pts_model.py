#!/usr/bin/env python3
"""Points-only (PTS) NBA main-line singles model & strict walk-forward backtester.

Pure Python standard library (zero external ML dependencies).
Replaces the old 22-script, 7-market, parlay/spread/total codebase with one focused loop:

  1. Builds leak-free pre-game features from player_games.csv (3 seasons).
     - Fixes baseline_rates.py pts bug (uses Empirical Bayes shrinkage + prior season + recency).
     - Removes absence_adjust.py flat -5% haircut.
     - Removes simulate_props.py 4% zero-point inflation.
  2. Joins against real DraftKings/FanDuel PTS closing lines from lines_history.csv.
  3. Runs strict chronological walk-forward evaluation (train strictly < test_date) comparing:
       - Old repo raw model (from lines_history.csv)
       - New fixed standalone PTS model (no market input)
       - Market de-vigged closing line (fair_o)
       - Market + intercept (league Over/Under calibration)
       - Market-anchored residual logistic regression (L2-regularized)
     Plus single-feature ablations to see what actually has signal vs. noise.
  4. Evaluates real betting ROI at best available book price & Closing Line Value (CLV).

Usage:
  python3 scripts/pts_model.py --backtest
  python3 scripts/pts_model.py --predict
  python3 scripts/pts_model.py --grade
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

GMT8 = timezone(timedelta(hours=8))

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grade_lines import dec, fair_power, norm  # noqa: E402

DATA = Path("data")
GAMES_CSV = DATA / "player_games.csv"
LINES_CSV = DATA / "lines_history.csv"
LINES_LATEST = DATA / "lines_latest.json"
INJ_OFFICIAL_HIST = DATA / "injuries_official_history.csv"
INJ_OFFICIAL_LATEST = DATA / "injuries_official_latest.csv"
SCHEDULE_CSV = DATA / "schedule.csv"
OUT_REPORT = DATA / "pts_backtest.json"
OUT_PICKS = DATA / "pts_picks_latest.json"
PICKS_LOG = DATA / "pts_picks_log.csv"
OUT_GRADE = DATA / "pts_grade.json"
DOCS_DIR = Path("docs")
OUT_DOCS_DATA = DOCS_DIR / "data.json"

LIVE_FEATS = ["logit_mkt", "f_usg_l5_l20", "f_missing_pts", "f_blowout_star", "f_miss_x_starter"]
LIVE_L2 = 50.0
LIVE_MODEL_NAME = "Market + f_usg_l5_l20 + f_missing_pts + f_blowout_star + f_miss_x_starter"
LOG_COLS = [
    "logged_utc", "game_date", "team", "player", "line", "side",
    "price", "book", "model_p", "mkt_p", "ev", "usg_trend", "model",
]

# Empirical Bayes constants for PTS per minute (fixed: old repo had K=0, a=0, c=0!)
PRIOR_MIN_SEASON = 0.25   # weight on previous season minutes/pts
EB_K_MIN = 250.0          # shrink player PPM toward prior using K minutes
LEAGUE_PPM = 0.45         # fallback league average pts/min
EWMA_ALPHA = 0.20         # recency smoothing for points & minutes
DEF_K_GAMES = 15.0        # shrink opponent defensive pts-allowed factor toward 1.0


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def logit(p: float, eps: float = 1e-4) -> float:
    p = min(max(p, eps), 1.0 - eps)
    return math.log(p / (1.0 - p))


def norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def solve_linear(A: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for i in range(n):
        piv = max(range(i, n), key=lambda r: abs(M[r][i]))
        M[i], M[piv] = M[piv], M[i]
        div = M[i][i] if abs(M[i][i]) > 1e-12 else 1e-12
        for j in range(i, n + 1):
            M[i][j] /= div
        for r in range(n):
            if r == i:
                continue
            f = M[r][i]
            if f == 0.0:
                continue
            for j in range(i, n + 1):
                M[r][j] -= f * M[i][j]
    return [M[i][n] for i in range(n)]


def fit_logreg(xs: list[list[float]], ys: list[float], l2: float = 50.0, iters: int = 25) -> list[float]:
    """L2-regularized logistic regression via Newton-Raphson. Intercept (index 0) is unpenalized."""
    d = len(xs[0])
    w = [0.0] * d
    for _ in range(iters):
        g = [0.0] * d
        H = [[0.0] * d for _ in range(d)]
        for x, y in zip(xs, ys):
            z = sum(wi * xi for wi, xi in zip(w, x))
            p = sigmoid(z)
            diff = p - y
            wt = max(p * (1.0 - p), 1e-6)
            for i in range(d):
                xi = x[i]
                g[i] += diff * xi
                if xi != 0.0:
                    wxi = wt * xi
                    row_h = H[i]
                    for j in range(d):
                        row_h[j] += wxi * x[j]
        for i in range(1, d):
            g[i] += l2 * w[i]
            H[i][i] += l2
        step = solve_linear(H, g)
        w = [wi - si for wi, si in zip(w, step)]
        if max(abs(si) for si in step) < 1e-7:
            break
    return w


def fit_standardizer(xs: list[list[float]]) -> tuple[list[float], list[float]]:
    """Return (mean, std) per feature; leaves index 0 (intercept) untouched."""
    d = len(xs[0])
    n = len(xs)
    means = [0.0] * d
    stds = [1.0] * d
    for j in range(1, d):
        m = sum(x[j] for x in xs) / n
        v = sum((x[j] - m) ** 2 for x in xs) / n
        means[j] = m
        stds[j] = math.sqrt(v) if v > 1e-12 else 1.0
    return means, stds


def apply_standardizer(xs: list[list[float]], means: list[float], stds: list[float]) -> list[list[float]]:
    return [[x[0]] + [(x[j] - means[j]) / stds[j] for j in range(1, len(x))] for x in xs]


def score_probs(probs: list[float], ys: list[float]) -> dict:
    n = len(ys)
    ll = br = 0.0
    for p, y in zip(probs, ys):
        pc = min(max(p, 1e-6), 1.0 - 1e-6)
        ll -= math.log(pc if y > 0.5 else 1.0 - pc)
        br += (pc - y) ** 2
    return {"n": n, "logloss": round(ll / n, 5), "brier": round(br / n, 5)}


def simulate_roi(rows: list[dict], probs: list[float], min_ev: float = 0.0, side_filter: str | None = None) -> dict:
    """Simulate betting best available DK/FD price whenever EV = p*dec - 1 > min_ev."""
    bets = wins = 0
    profit = 0.0
    clv_sum = 0.0
    for r, p_over in zip(rows, probs):
        y = r["over_won"]
        # Pick best EV side among Over and Under
        ev_o = p_over * r["o_dec"] - 1.0
        ev_u = (1.0 - p_over) * r["u_dec"] - 1.0
        best_side = None
        if side_filter == "o":
            if ev_o > min_ev:
                best_side = "o"
        elif side_filter == "u":
            if ev_u > min_ev:
                best_side = "u"
        else:
            if ev_o >= ev_u and ev_o > min_ev:
                best_side = "o"
            elif ev_u > ev_o and ev_u > min_ev:
                best_side = "u"
        if best_side is None:
            continue
        d = r["o_dec"] if best_side == "o" else r["u_dec"]
        won = (y == 1) if best_side == "o" else (y == 0)
        fair_close = r["fair_o"] if best_side == "o" else (1.0 - r["fair_o"])
        clv_sum += fair_close * d - 1.0  # expected value vs closing no-vig line
        bets += 1
        wins += int(won)
        profit += (d - 1.0) if won else -1.0
    if not bets:
        return {"bets": 0, "wins": 0, "win_rate": None, "units": 0.0, "roi": None, "clv_vs_close": None}
    return {
        "bets": bets,
        "wins": wins,
        "win_rate": round(wins / bets, 4),
        "units": round(profit, 2),
        "roi": round(profit / bets, 4),
        "clv_vs_close": round(clv_sum / bets, 4),
    }


def load_lines_pts() -> dict[tuple[str, str, str], dict]:
    """Load PTS closing lines + opening line movement + DK/FD disagreement.

    Key: (game_date, team, norm_player)
    """
    snaps: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    with open(LINES_CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("market") != "pts":
                continue
            try:
                line = float(r["line"])
                if line == int(line):  # skip integer push lines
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
                "old_p_over": float(r["our_p_over"]) if r.get("our_p_over") else None,
                "old_mean": float(r["our_mean"]) if r.get("our_mean") else None,
                "p_play": float(r["p_play"]) if r.get("p_play") else None,
            })

    out = {}
    for k, lst in snaps.items():
        lst.sort(key=lambda x: x["ts"])
        # Open = earliest timestamp; Close = latest timestamp
        open_ts = lst[0]["ts"]
        close_ts = lst[-1]["ts"]
        open_rows = [x for x in lst if x["ts"] == open_ts]
        close_rows = [x for x in lst if x["ts"] == close_ts]

        # Best available closing price per side; lowest-vig pair for de-vigged fair_o
        best_o = max(close_rows, key=lambda x: x["o_dec"])
        best_u = max(close_rows, key=lambda x: x["u_dec"])
        # Only use same-line pairs matching the primary closing line (median closing line)
        close_line = close_rows[-1]["line"]
        same_line_close = [x for x in close_rows if x["line"] == close_line]
        if not same_line_close:
            continue
        best_pair = min(same_line_close, key=lambda x: 1.0 / x["o_dec"] + 1.0 / x["u_dec"])
        best_o = max(same_line_close, key=lambda x: x["o_dec"])
        best_u = max(same_line_close, key=lambda x: x["u_dec"])

        open_line = open_rows[0]["line"]
        open_fair = open_rows[0]["fair_o"]
        # Probability-equivalent movement: shift in line + shift in fair_o
        line_move = close_line - open_line
        fair_move = (best_pair["fair_o"] - open_fair) if line_move == 0 else 0.0

        # Book disagreement on closing snapshot (DK vs FD fair_o on same line)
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
            "old_p_over": best_pair["old_p_over"],
            "old_mean": best_pair["old_mean"],
            "p_play": best_pair["p_play"],
            "line_move": line_move,
            "fair_move": fair_move,
            "n_snaps": len({x["ts"] for x in lst}),
            "dk_minus_fd": dk_minus_fd,
            "close_ts": close_ts,
        }
    return out


def _days_between(d1: str, d2: str) -> int:
    # Fast YYYY-MM-DD difference
    from datetime import date
    a = date(int(d1[:4]), int(d1[5:7]), int(d1[8:10]))
    b = date(int(d2[:4]), int(d2[5:7]), int(d2[8:10]))
    return (b - a).days


def load_injuries_out(include_latest: bool = False) -> dict[tuple[str, str], set[str]]:
    """Map (game_date_et, team) -> set of norm(player) listed Out/Doubtful in the latest pre-tipoff official report."""
    tipoff: dict[tuple[str, str], str] = {}
    if GAMES_CSV.exists():
        with open(GAMES_CSV, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                k = (r.get("game_date_et", ""), r.get("team", ""))
                if k not in tipoff and r.get("tipoff_utc"):
                    tipoff[k] = r["tipoff_utc"].replace("Z", "+00:00")

    status_by_key: dict[tuple[str, str, str], tuple[str, str]] = {}
    sources = [INJ_OFFICIAL_HIST]
    if include_latest:
        sources.append(INJ_OFFICIAL_LATEST)
    for path in sources:
        if not path.exists():
            continue
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                gd = (r.get("game_date_et") or "").strip()
                tm = (r.get("team") or "").strip()
                pn = (r.get("player_norm") or norm(r.get("player_raw", ""))).strip()
                rep = (r.get("report_utc") or "").strip()
                st = (r.get("status") or "").strip().lower()
                if not gd or not tm or not pn:
                    continue
                tip = tipoff.get((gd, tm))
                if tip and rep:
                    try:
                        if datetime.fromisoformat(rep) >= datetime.fromisoformat(tip):
                            continue
                    except ValueError:
                        pass
                k = (gd, tm, pn)
                prev = status_by_key.get(k)
                if prev is None or rep >= prev[0]:
                    status_by_key[k] = (rep, st)

    out: dict[tuple[str, str], set[str]] = defaultdict(set)
    for (gd, tm, pn), (_rep, st) in status_by_key.items():
        if st in ("out", "doubtful"):
            out[(gd, tm)].add(pn)
    return out


def build_dataset(lines_map: dict[tuple[str, str, str], dict]) -> list[dict]:
    """Chronologically walk player_games.csv, building strictly leak-free features before updating state."""
    inj_out = load_injuries_out(include_latest=False)
    # Group box scores by date so same-day games never leak into each other
    by_date: dict[str, list[dict]] = defaultdict(list)
    with open(GAMES_CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["season_type"] not in ("2", "3", "5"):
                continue
            by_date[r["game_date_et"]].append(r)

    # Player historical state (updated ONLY after a date is processed)
    p_hist = defaultdict(lambda: deque(maxlen=25))  # (pts, min, fga, fta, fgm, tpm, ftm, starter, date)
    p_szn: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0.0])  # g, min, pts, fga, fta
    p_last_szn: dict[str, list[float]] = {}  # norm -> [g, min, pts, fga, fta] from previous season
    p_ewma_pts: dict[str, float] = {}
    p_ewma_min: dict[str, float] = {}
    p_last_date: dict[str, str] = {}
    team_last_date: dict[str, str] = {}

    # Opponent defense state: rolling sum of (actual_pts, expected_pts) across players faced
    opp_def_act: dict[str, float] = defaultdict(float)
    opp_def_exp: dict[str, float] = defaultdict(float)
    opp_def_games: dict[str, set] = defaultdict(set)
    # Team pace proxy: rolling team pts scored/allowed per game
    team_pts_hist = defaultdict(lambda: deque(maxlen=15))
    opp_pts_hist = defaultdict(lambda: deque(maxlen=15))
    # Rolling team scoring margin (pts_for - pts_against) over last 15 games (strictly prior)
    team_margin_hist = defaultdict(lambda: deque(maxlen=15))

    cur_season: str | None = None
    dataset: list[dict] = []

    for gdate in sorted(by_date.keys()):
        day_rows = by_date[gdate]
        season_y = day_rows[0]["season_year"]
        if cur_season is not None and season_y != cur_season:
            # Roll current season into last season
            for (pn, sy), vals in list(p_szn.items()):
                if sy == cur_season and vals[1] >= 100.0:
                    p_last_szn[pn] = list(vals)
            # Decay opponent defense toward neutral
            for t in list(opp_def_act.keys()):
                opp_def_act[t] *= 0.25
                opp_def_exp[t] *= 0.25
                opp_def_games[t] = set()
        cur_season = season_y

        # 1. Extract features for any matched closing PTS line on this date
        for r in day_rows:
            if r["dnp"] == "1":
                continue
            try:
                actual_min = float(r["min"] or 0)
                actual_pts = float(r["pts"] or 0)
            except ValueError:
                continue
            if actual_min <= 0:
                continue

            pn = norm(r["player"])
            key = (gdate, r["team"], pn)
            ln = lines_map.get(key)
            if ln is None:
                continue

            line = ln["line"]
            if actual_pts == line:
                continue  # push

            hist = list(p_hist[pn])
            szn = p_szn[(pn, season_y)]
            last_szn = p_last_szn.get(pn)

            # Need at least 3 prior games for meaningful features
            if len(hist) < 3:
                continue

            # Empirical Bayes shrunk points-per-minute (fixes old K=0, a=0, c=0 bug!)
            prior_min = last_szn[1] * PRIOR_MIN_SEASON if last_szn else 0.0
            prior_pts = last_szn[2] * PRIOR_MIN_SEASON if last_szn else 0.0
            tot_min = szn[1] + prior_min
            tot_pts = szn[2] + prior_pts
            ppm_eb = (tot_pts + EB_K_MIN * LEAGUE_PPM) / (tot_min + EB_K_MIN)

            # Recent windows
            l5 = hist[-5:]
            l10 = hist[-10:]
            l20 = hist[-20:]
            l3 = hist[-3:]
            pts_l5 = sum(x[0] for x in l5) / len(l5)
            pts_l10 = sum(x[0] for x in l10) / len(l10)
            pts_l20 = sum(x[0] for x in l20) / len(l20)
            pts_szn = (szn[2] / szn[0]) if szn[0] >= 1 else pts_l10

            min_l3 = sum(x[1] for x in l3) / len(l3)
            min_l5 = sum(x[1] for x in l5) / len(l5)
            min_l10 = sum(x[1] for x in l10) / len(l10)
            min_szn = (szn[1] / szn[0]) if szn[0] >= 1 else min_l10

            ewma_pts = p_ewma_pts.get(pn, pts_l10)
            ewma_min = p_ewma_min.get(pn, min_l10)

            # Variance of recent scoring
            pts_var10 = sum((x[0] - pts_l10) ** 2 for x in l10) / len(l10)
            pts_sd10 = max(math.sqrt(pts_var10), 2.5)

            # Usage proxy: (FGA + 0.44 * FTA) / min
            def usg(rows_sub):
                tm = sum(x[1] for x in rows_sub)
                if tm <= 0:
                    return 0.0
                return sum(x[2] + 0.44 * x[3] for x in rows_sub) / tm

            usg_l5 = usg(l5)
            usg_l20 = usg(l20)
            usg_szn = ((szn[3] + 0.44 * szn[4]) / szn[1]) if szn[1] >= 50 else usg_l20
            f_usg_l5_l20 = usg_l5 - usg_l20

            # Sum of season-avg PTS of teammates officially listed Out/Doubtful before tipoff
            missing_pts = 0.0
            for t_pn in inj_out.get((gdate, r["team"]), ()):
                if t_pn == pn:
                    continue
                t_szn = p_szn.get((t_pn, season_y))
                if t_szn and t_szn[0] >= 3 and t_szn[1] >= 30:
                    missing_pts += t_szn[2] / t_szn[0]

            # True shooting % regression indicator (recent TS% vs longer window TS%)
            def ts_pct(rows_sub):
                pts_s = sum(x[0] for x in rows_sub)
                tsa_s = 2.0 * sum(x[2] + 0.44 * x[3] for x in rows_sub)
                return (pts_s / tsa_s) if tsa_s > 10 else 0.56

            ts_diff = ts_pct(l5) - ts_pct(l20)

            # Opponent defense factor (shrunk toward 1.0)
            opp = r["opp"]
            ng_opp = len(opp_def_games[opp])
            if opp_def_exp[opp] > 100.0:
                raw_def = opp_def_act[opp] / opp_def_exp[opp]
                opp_def = (raw_def * ng_opp + 1.0 * DEF_K_GAMES) / (ng_opp + DEF_K_GAMES)
            else:
                opp_def = 1.0
            opp_def = min(max(opp_def, 0.88), 1.12)

            # Team / opp total scoring environment
            opp_pa = (sum(opp_pts_hist[opp]) / len(opp_pts_hist[opp])) if opp_pts_hist[opp] else 113.0
            team_pf = (sum(team_pts_hist[r["team"]]) / len(team_pts_hist[r["team"]])) if team_pts_hist[r["team"]] else 113.0

            # Standalone fixed PTS projection (NO flat -5% haircut, NO 4% zero-point inflation!)
            # Blend recent EWMA min (65%) with season/L10 min (35%)
            proj_min = 0.55 * ewma_min + 0.25 * min_l10 + 0.20 * min_szn
            # Blend EB PPM (75%) with recent L5 PPM (25%)
            l5_ppm = sum(x[0] for x in l5) / max(sum(x[1] for x in l5), 1.0)
            proj_ppm = 0.78 * ppm_eb + 0.22 * l5_ppm
            proj_pts = proj_min * proj_ppm * opp_def

            # Normal approximation probability for standalone model (sigma calibrated to ~32% of proj + 2.5)
            # Note: actual NBA pts std dev scales with sqrt(mean) + overdispersion
            sigma_pts = max(math.sqrt(max(proj_pts, 1.0) * 2.2) * 1.12, pts_sd10 * 0.85, 3.0)
            p_over_fixed = min(max(1.0 - norm_cdf((line - proj_pts) / sigma_pts), 0.01), 0.99)

            # Rest / back-to-back
            t_last = team_last_date.get(r["team"])
            days_rest = min(_days_between(t_last, gdate), 5) if t_last else 2
            b2b = 1.0 if days_rest == 1 else 0.0
            home = 1.0 if r["home"] == "1" else 0.0
            starter_l5 = sum(x[7] for x in l5) / len(l5)
            # Projected mismatch magnitude * starter probability (books over-discount starters in blowouts)
            t_mgn = (sum(team_margin_hist[r["team"]]) / len(team_margin_hist[r["team"]])) if team_margin_hist[r["team"]] else 0.0
            o_mgn = (sum(team_margin_hist[opp]) / len(team_margin_hist[opp])) if team_margin_hist[opp] else 0.0
            f_blowout_star = abs(t_mgn - o_mgn) * starter_l5
            f_miss_x_starter = missing_pts * starter_l5

            dataset.append({
                "game_date": gdate,
                "team": r["team"],
                "opp": opp,
                "player": ln["player"],
                "line": line,
                "actual_pts": actual_pts,
                "actual_min": actual_min,
                "over_won": 1.0 if actual_pts > line else 0.0,
                "fair_o": ln["fair_o"],
                "logit_mkt": logit(ln["fair_o"]),
                "o_dec": ln["o_dec"],
                "u_dec": ln["u_dec"],
                "over_price": ln["over_price"],
                "under_price": ln["under_price"],
                "old_p_over": ln["old_p_over"],
                "old_mean": ln["old_mean"],
                "p_over_fixed": p_over_fixed,
                "logit_fixed": logit(p_over_fixed),
                "proj_pts": round(proj_pts, 2),
                # Residual features
                "f_proj_diff": proj_pts - line,
                "f_l5_diff": pts_l5 - line,
                "f_l10_diff": pts_l10 - line,
                "f_l20_diff": pts_l20 - line,
                "f_ewma_diff": ewma_pts - line,
                "f_szn_diff": pts_szn - line,
                "f_min_trend": min_l3 - min_l10,
                "f_usg_trend": usg_l5 - usg_szn,
                "f_usg_l5_l20": f_usg_l5_l20,
                "f_missing_pts": missing_pts,
                "f_blowout_star": f_blowout_star,
                "f_miss_x_starter": f_miss_x_starter,
                "f_ts_diff": ts_diff,
                "f_opp_def": opp_def - 1.0,
                "f_env": (opp_pa + team_pf - 226.0) / 10.0,
                "f_b2b": b2b,
                "f_home": home,
                "f_starter_l5": starter_l5,
                "f_line_z": (line - pts_szn) / pts_sd10,
                "f_line_move": ln["line_move"],
                "f_fair_move": ln["fair_move"],
                "f_dk_fd": ln["dk_minus_fd"],
                "f_old_diff": (ln["old_mean"] - line) if ln["old_mean"] is not None else 0.0,
                "f_old_logit": logit(ln["old_p_over"]) if ln["old_p_over"] is not None else logit(ln["fair_o"]),
            })

        # 2. Update historical state with this date's actual results
        team_totals_today: dict[tuple[str, str], float] = defaultdict(float)  # (team, opp) -> pts
        for r in day_rows:
            if r["dnp"] == "1":
                continue
            try:
                mn = float(r["min"] or 0)
                pts = float(r["pts"] or 0)
                fga = float(r["fga"] or 0)
                fta = float(r["fta"] or 0)
                fgm = float(r["fgm"] or 0)
                tpm = float(r["tpm"] or 0)
                ftm = float(r["ftm"] or 0)
            except ValueError:
                continue
            if mn <= 0:
                continue
            pn = norm(r["player"])
            st = 1.0 if r.get("starter") == "1" else 0.0
            team = r["team"]
            opp = r["opp"]

            # Update opponent defense using prior player PPM * actual minutes
            szn = p_szn[(pn, season_y)]
            last_szn = p_last_szn.get(pn)
            prior_min = last_szn[1] * PRIOR_MIN_SEASON if last_szn else 0.0
            prior_pts = last_szn[2] * PRIOR_MIN_SEASON if last_szn else 0.0
            ppm_prior = (szn[2] + prior_pts + EB_K_MIN * LEAGUE_PPM) / (szn[1] + prior_min + EB_K_MIN)
            opp_def_act[opp] += pts
            opp_def_exp[opp] += ppm_prior * mn
            opp_def_games[opp].add(r["event_id"])

            p_hist[pn].append((pts, mn, fga, fta, fgm, tpm, ftm, st, gdate))
            szn[0] += 1.0
            szn[1] += mn
            szn[2] += pts
            szn[3] += fga
            szn[4] += fta
            if pn in p_ewma_pts:
                p_ewma_pts[pn] = EWMA_ALPHA * pts + (1.0 - EWMA_ALPHA) * p_ewma_pts[pn]
                p_ewma_min[pn] = EWMA_ALPHA * mn + (1.0 - EWMA_ALPHA) * p_ewma_min[pn]
            else:
                p_ewma_pts[pn] = pts
                p_ewma_min[pn] = mn
            p_last_date[pn] = gdate
            team_last_date[team] = gdate
            team_totals_today[(team, opp)] += pts

        for (t, o), pts in team_totals_today.items():
            if pts >= 70:
                team_pts_hist[t].append(pts)
                opp_pts_hist[o].append(pts)
                opp_pts = team_totals_today.get((o, t), pts)
                team_margin_hist[t].append(pts - opp_pts)

    return dataset


def walk_forward_eval(dataset: list[dict], feature_names: list[str], l2: float = 150.0, warmup_frac: float = 0.40) -> tuple[list[dict], list[float]]:
    """Strict daily expanding-window walk-forward evaluation.

    For every test day d >= split_date, fit ONLY on rows with game_date < d.
    """
    days = sorted({r["game_date"] for r in dataset})
    start_idx = int(len(days) * warmup_frac)
    test_days = days[start_idx:]

    eval_rows: list[dict] = []
    eval_probs: list[float] = []
    for d in test_days:
        tr = [r for r in dataset if r["game_date"] < d]
        te = [r for r in dataset if r["game_date"] == d]
        if not tr or not te:
            continue
        xs_tr = [[1.0] + [r[f] for f in feature_names] for r in tr]
        ys_tr = [r["over_won"] for r in tr]
        xs_te = [[1.0] + [r[f] for f in feature_names] for r in te]

        means, stds = fit_standardizer(xs_tr)
        xs_tr_s = apply_standardizer(xs_tr, means, stds)
        xs_te_s = apply_standardizer(xs_te, means, stds)
        w = fit_logreg(xs_tr_s, ys_tr, l2=l2)

        for r, x in zip(te, xs_te_s):
            p = sigmoid(sum(wi * xi for wi, xi in zip(w, x)))
            eval_rows.append(r)
            eval_probs.append(p)
    return eval_rows, eval_probs


def run_backtest() -> int:
    print("Loading PTS closing lines...")
    lines_map = load_lines_pts()
    print(f"  {len(lines_map)} unique (date, team, player) PTS closing lines loaded.")

    print("Building leak-free chronological dataset from player_games.csv...")
    ds = build_dataset(lines_map)
    days = sorted({r["game_date"] for r in ds})
    print(f"  {len(ds)} matched PTS player-games across {len(days)} days ({days[0]} -> {days[-1]}).")
    over_rate = sum(r["over_won"] for r in ds) / len(ds)
    print(f"  Overall Over win rate: {over_rate:.3%}  |  Under win rate: {1 - over_rate:.3%}")

    # Strict walk-forward test window: last 60% of days
    split_day = days[int(len(days) * 0.40)]
    te_rows = [r for r in ds if r["game_date"] >= split_day]
    ys = [r["over_won"] for r in te_rows]
    print(f"\nWalk-forward out-of-sample window: {split_day} -> {days[-1]} ({len(te_rows)} player-games, {len([d for d in days if d >= split_day])} days)")

    results = {}

    # Baselines
    p_coin = [0.5] * len(te_rows)
    p_mkt = [r["fair_o"] for r in te_rows]
    p_old = [r["old_p_over"] if r["old_p_over"] is not None else r["fair_o"] for r in te_rows]
    p_fixed = [r["p_over_fixed"] for r in te_rows]

    baselines = [
        ("0. Coin flip (50/50)", p_coin),
        ("1. Market de-vigged (closing)", p_mkt),
        ("2. Old repo raw model", p_old),
        ("3. New fixed standalone PTS", p_fixed),
    ]

    print("\n=== STRICT OUT-OF-SAMPLE ACCURACY (lower log-loss / Brier is better) ===")
    for label, probs in baselines:
        sc = score_probs(probs, ys)
        roi_0 = simulate_roi(te_rows, probs, min_ev=0.0)
        roi_3 = simulate_roi(te_rows, probs, min_ev=0.03)
        print(f"  {label:<36} LL={sc['logloss']:.5f}  Brier={sc['brier']:.5f}  "
              f"EV>0%: {roi_0['bets']:4d} bets ROI={str(roi_0['roi']):>7}  "
              f"EV>3%: {roi_3['bets']:4d} bets ROI={str(roi_3['roi']):>7}")
        results[label] = {"score": sc, "ev_0": roi_0, "ev_3": roi_3}

    # Walk-forward market-anchored models
    all_residual_feats = [
        "logit_mkt", "f_proj_diff", "f_l5_diff", "f_l10_diff", "f_ewma_diff", "f_szn_diff",
        "f_min_trend", "f_usg_trend", "f_usg_l5_l20", "f_missing_pts", "f_blowout_star", "f_miss_x_starter", "f_ts_diff", "f_opp_def", "f_env",
        "f_b2b", "f_home", "f_starter_l5", "f_line_z", "f_line_move", "f_fair_move", "f_dk_fd",
    ]
    models = [
        ("4. Market + intercept (bias fix)", ["logit_mkt"], 10.0),
        ("5. Market + new fixed logit", ["logit_mkt", "logit_fixed"], 50.0),
        ("6. Market + old model logit", ["logit_mkt", "f_old_logit"], 50.0),
        ("7. Market + line move & DK-FD", ["logit_mkt", "f_line_move", "f_fair_move", "f_dk_fd"], 50.0),
        ("8. Market + rest/home/env/def", ["logit_mkt", "f_b2b", "f_home", "f_env", "f_opp_def"], 50.0),
        ("9. Market + minutes/usage/TS%", ["logit_mkt", "f_min_trend", "f_usg_trend", "f_ts_diff", "f_starter_l5"], 50.0),
        ("10. Market + ALL features (L2=100)", all_residual_feats, 100.0),
        ("11. Market + ALL features (L2=500)", all_residual_feats, 500.0),
        ("12. Market + ALL features (L2=2000)", all_residual_feats, 2000.0),
        ("13. Market + usg_trend (prev LIVE)", ["logit_mkt", "f_usg_trend"], 50.0),
        ("14. Mkt+usg_l5_l20+miss (prev LIVE)", ["logit_mkt", "f_usg_l5_l20", "f_missing_pts"], 50.0),
        ("15. Mkt+usg+miss+blowout (prev LIVE)", ["logit_mkt", "f_usg_l5_l20", "f_missing_pts", "f_blowout_star"], 50.0),
        ("16. Mkt+usg+miss+blow+m*st(LIVE)", LIVE_FEATS, LIVE_L2),
    ]

    for label, feats, l2 in models:
        er, ep = walk_forward_eval(ds, feats, l2=l2, warmup_frac=0.40)
        ey = [r["over_won"] for r in er]
        sc = score_probs(ep, ey)
        roi_0 = simulate_roi(er, ep, min_ev=0.0)
        roi_3 = simulate_roi(er, ep, min_ev=0.03)
        roi_5 = simulate_roi(er, ep, min_ev=0.05)
        print(f"  {label:<36} LL={sc['logloss']:.5f}  Brier={sc['brier']:.5f}  "
              f"EV>0%: {roi_0['bets']:4d} bets ROI={str(roi_0['roi']):>7}  "
              f"EV>3%: {roi_3['bets']:4d} bets ROI={str(roi_3['roi']):>7}  "
              f"EV>5%: {roi_5['bets']:4d} bets ROI={str(roi_5['roi']):>7}")
        results[label] = {"score": sc, "ev_0": roi_0, "ev_3": roi_3, "ev_5": roi_5}

    # Check raw baseline: blind every Under & blind every Over
    print("\n=== BLIND BASELINES (same out-of-sample window) ===")
    all_o = simulate_roi(te_rows, [1.0] * len(te_rows), min_ev=-999, side_filter="o")
    all_u = simulate_roi(te_rows, [0.0] * len(te_rows), min_ev=-999, side_filter="u")
    print(f"  Every PTS Over  : {all_o['bets']:4d} bets  WR={all_o['win_rate']:.3%}  units={all_o['units']:+.2f}  ROI={all_o['roi']:+.3%}")
    print(f"  Every PTS Under : {all_u['bets']:4d} bets  WR={all_u['win_rate']:.3%}  units={all_u['units']:+.2f}  ROI={all_u['roi']:+.3%}")

    # Single-feature ablation against Market + intercept
    base_ll = results["4. Market + intercept (bias fix)"]["score"]["logloss"]
    print(f"\n=== SINGLE-FEATURE ABLATION (vs Market+intercept LL={base_ll:.5f}) ===")
    ablations = []
    for f in all_residual_feats[1:]:
        er, ep = walk_forward_eval(ds, ["logit_mkt", f], l2=50.0, warmup_frac=0.40)
        sc = score_probs(ep, [r["over_won"] for r in er])
        delta = sc["logloss"] - base_ll
        ablations.append((delta, f, sc["logloss"]))
    ablations.sort()
    for delta, f, ll in ablations:
        mark = "  <-- helps" if delta < -0.0001 else ("  (hurts)" if delta > 0.0001 else "")
        print(f"  +{f:<16} LL={ll:.5f}  delta={delta:+.5f}{mark}")

    # Save report
    best_mkt_ll = results["1. Market de-vigged (closing)"]["score"]["logloss"]
    best_model_name = min(
        (k for k in results if not k.startswith("0.") and not k.startswith("1.")),
        key=lambda k: results[k]["score"]["logloss"],
    )
    best_ll = results[best_model_name]["score"]["logloss"]
    summary = {
        "total_matched_rows": len(ds),
        "days": len(days),
        "date_range": [days[0], days[-1]],
        "oos_start": split_day,
        "oos_rows": len(te_rows),
        "overall_over_rate": round(over_rate, 4),
        "market_closing_logloss": best_mkt_ll,
        "best_model": best_model_name,
        "best_model_logloss": best_ll,
        "beats_closing_market_logloss": best_ll < best_mkt_ll,
        "blind_over": all_o,
        "blind_under": all_u,
        "models": results,
        "feature_ablation": [{"feature": f, "logloss": ll, "delta_vs_mkt_intercept": round(d, 5)} for d, f, ll in ablations],
    }
    OUT_REPORT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved report -> {OUT_REPORT}")
    print(f"VERDICT: Best model = '{best_model_name}' (LL={best_ll:.5f} vs market={best_mkt_ll:.5f})")
    print(f"  Beats closing market log-loss? {'YES' if best_ll < best_mkt_ll else 'NO'}")
    return 0


def _to_iso_date(date_str: str) -> str:
    s = (date_str or "").strip()
    if "/" in s:
        try:
            return datetime.strptime(s, "%d/%m/%Y").strftime("%Y-%m-%d")
        except ValueError:
            return s
    return s


def _log_picks(qualified: list[dict], logged_utc: str) -> int:
    """Append newly qualified picks to PICKS_LOG, keeping the first frozen pre-game pick per (game_date, team, norm(player))."""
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
            iso = _to_iso_date(r.get("date", ""))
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
    """Score today's live PTS lines from data/lines_latest.json and print a Markdown table.

    When running in GitHub Actions, appends the table to $GITHUB_STEP_SUMMARY so you can read
    the picks right in the Action run summary without any HTML viewer.
    """
    import os
    lines_map = load_lines_pts()
    ds = build_dataset(lines_map)
    if len(ds) < 100:
        print("Not enough historical PTS rows to fit the model yet.")
        return 0

    # Fit clean live model: Market + f_usg_trend (no deleted-simulator placeholder)
    feats = LIVE_FEATS
    xs_tr = [[1.0] + [r[f] for f in feats] for r in ds]
    ys_tr = [r["over_won"] for r in ds]
    means, stds = fit_standardizer(xs_tr)
    xs_tr_s = apply_standardizer(xs_tr, means, stds)
    w = fit_logreg(xs_tr_s, ys_tr, l2=LIVE_L2)

    # Load latest live lines and guard against stale previous-day lines
    if not LINES_LATEST.exists():
        msg = (
            "## NBA Points Singles — Waiting for Lines\n\n"
            "> ⚠️ **The lines haven't been posted yet.** `data/lines_latest.json` does not exist yet.\n"
            "> Re-run **Pre-game PTS refresh** closer to tipoff once DraftKings/FanDuel post today's PTS lines.\n"
        )
        print(msg)
        summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary_path:
            with open(summary_path, "a", encoding="utf-8") as sf:
                sf.write(msg)
        return 0
    latest = json.loads(LINES_LATEST.read_text(encoding="utf-8"))
    all_players = latest.get("players", [])

    from zoneinfo import ZoneInfo
    today_et = datetime.now(ZoneInfo("America/New_York")).date().isoformat()
    players = [p for p in all_players if _to_iso_date(p.get("d", "")) >= today_et]
    dates_found = sorted({_to_iso_date(p.get("d", "")) for p in all_players if p.get("d")})
    latest_found = dates_found[-1] if dates_found else "none"
    is_stale = not players
    score_players = players if players else [p for p in all_players if _to_iso_date(p.get("d", "")) == latest_found]

    # Build quick lookup for each player's latest usage trend, starter_l5, season-avg PTS, rolling team margins, and game logs
    inj_out = load_injuries_out(include_latest=True)
    opp_map: dict[tuple[str, str], str] = {}
    if SCHEDULE_CSV.exists():
        with open(SCHEDULE_CSV, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                gd = (r.get("game_date_et") or "").strip()
                hm = (r.get("home") or "").strip()
                aw = (r.get("away") or "").strip()
                if gd and hm and aw:
                    opp_map[(gd, hm)] = aw
                    opp_map[(gd, aw)] = hm
    if INJ_OFFICIAL_LATEST.exists():
        with open(INJ_OFFICIAL_LATEST, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                gd = (r.get("game_date_et") or "").strip()
                mu = (r.get("matchup") or "").strip()
                if gd and "@" in mu:
                    aw, hm = [x.strip() for x in mu.split("@", 1)]
                    if aw and hm:
                        opp_map.setdefault((gd, aw), hm)
                        opp_map.setdefault((gd, hm), aw)
    if LINES_CSV.exists():
        with open(LINES_CSV, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                gd = (r.get("game_date") or "").strip()
                tm = (r.get("team") or "").strip()
                op = (r.get("opp") or "").strip()
                if gd and tm and op:
                    opp_map.setdefault((gd, tm), op)

    def _safe_int(val: object) -> int:
        try:
            return int(round(float(val or 0)))
        except (ValueError, TypeError):
            return 0

    p_hist = defaultdict(lambda: deque(maxlen=25))
    p_szn = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0.0])  # games, min, pts, fga, fta
    p_logs: dict[str, list[dict]] = defaultdict(list)
    team_margin_hist = defaultdict(lambda: deque(maxlen=15))
    by_game_pts: dict[tuple[str, str, str], float] = defaultdict(float)  # (date, team, opp) -> pts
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
                fga = float(r["fga"] or 0)
                fta = float(r["fta"] or 0)
            except ValueError:
                continue
            pn = norm(r["player"])
            gd = (r.get("game_date_et") or "").strip()
            sy = r["season_year"]
            st = 1.0 if r.get("starter") == "1" else 0.0
            p_hist[pn].append((mn, fga, fta, st))
            p_logs[pn].append({
                "date": gd,
                "season_year": sy,
                "opp": (r.get("opp") or "").strip(),
                "home": r.get("home") == "1",
                "min": round(mn, 1),
                "pts": _safe_int(pts),
                "reb": _safe_int(r.get("reb")),
                "ast": _safe_int(r.get("ast")),
                "fgm": _safe_int(r.get("fgm")),
                "fga": _safe_int(fga),
                "tpm": _safe_int(r.get("tpm")),
                "tpa": _safe_int(r.get("tpa")),
                "ftm": _safe_int(r.get("ftm")),
                "fta": _safe_int(fta),
            })
            s = p_szn[(pn, sy)]
            s[0] += 1.0
            s[1] += mn
            s[2] += pts
            s[3] += fga
            s[4] += fta
            by_game_pts[(gd, r["team"], r["opp"])] += pts
            if latest_sy is None or sy > latest_sy:
                latest_sy = sy

    for (gd, tm, op), pts in sorted(by_game_pts.items()):
        if pts >= 70:
            opp_pts = by_game_pts.get((gd, op, tm), pts)
            team_margin_hist[tm].append(pts - opp_pts)

    picks = []
    for p in score_players:
        pts_block = p.get("pts")
        if not isinstance(pts_block, dict):
            continue
        main_rows = pts_block.get("m") or []
        if not main_rows:
            continue
        # Use lowest-vig main line pair
        parsed = []
        for row in main_rows:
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
        iso_date = _to_iso_date(p.get("d", ""))
        hist = list(p_hist.get(pn, []))
        l5 = hist[-5:]
        l20 = hist[-20:]
        if len(l5) >= 3:
            usg_l5 = sum(x[1] + 0.44 * x[2] for x in l5) / max(sum(x[0] for x in l5), 1.0)
            usg_l20 = sum(x[1] + 0.44 * x[2] for x in l20) / max(sum(x[0] for x in l20), 1.0)
            starter_l5 = sum(x[3] for x in l5) / len(l5)
        else:
            usg_l5 = 0.0
            usg_l20 = 0.0
            starter_l5 = 0.0
        f_usg_l5_l20 = usg_l5 - usg_l20

        missing_pts = 0.0
        for t_pn in inj_out.get((iso_date, team), ()):
            if t_pn == pn:
                continue
            t_szn = p_szn.get((t_pn, latest_sy))
            if t_szn and t_szn[0] >= 3 and t_szn[1] >= 30:
                missing_pts += t_szn[2] / t_szn[0]

        opp = opp_map.get((iso_date, team), "")
        if opp and team_margin_hist[team] and team_margin_hist[opp]:
            t_mgn = sum(team_margin_hist[team]) / len(team_margin_hist[team])
            o_mgn = sum(team_margin_hist[opp]) / len(team_margin_hist[opp])
            f_blowout_star = abs(t_mgn - o_mgn) * starter_l5
        else:
            f_blowout_star = 0.0

        f_miss_x_starter = missing_pts * starter_l5
        x = [1.0, logit(fair_o), f_usg_l5_l20, missing_pts, f_blowout_star, f_miss_x_starter]
        xs = apply_standardizer([x], means, stds)[0]
        p_over = sigmoid(sum(wi * xi for wi, xi in zip(w, xs)))
        p_under = 1.0 - p_over
        ev_o = p_over * best_o[4] - 1.0
        ev_u = p_under * best_u[5] - 1.0
        if ev_o >= ev_u:
            side, price, book, prob, ev = "OVER", best_o[2], best_o[0], p_over, ev_o
        else:
            side, price, book, prob, ev = "UNDER", best_u[3], best_u[0], p_under, ev_u

        # Strictly prior game logs for Last 5 & current-season H2H vs opponent
        prior_logs = [g for g in p_logs.get(pn, []) if g["date"] < iso_date]
        last5_games = [
            {k: v for k, v in g.items() if k != "season_year"}
            for g in prior_logs[-5:]
        ][::-1]  # newest first
        h2h_match = next(
            (g for g in reversed(prior_logs) if g["season_year"] == latest_sy and opp and g["opp"] == opp),
            None,
        )
        h2h_season = {k: v for k, v in h2h_match.items() if k != "season_year"} if h2h_match else None

        picks.append({
            "date": p.get("d", ""),
            "iso_date": iso_date,
            "player": p.get("n", ""),
            "team": team,
            "opp": opp,
            "line": line,
            "side": side,
            "price": int(round(price)),
            "book": book,
            "model_p": round(prob, 4),
            "mkt_p": round(fair_o if side == "OVER" else 1.0 - fair_o, 4),
            "ev": round(ev, 4),
            "usg_trend": round(f_usg_l5_l20, 4),
            "missing_pts": round(missing_pts, 1),
            "blowout_star": round(f_blowout_star, 1),
            "last5": last5_games,
            "h2h_season": h2h_season,
        })

    picks.sort(key=lambda r: (-r["model_p"], -r["ev"]))
    qualified = [r for r in picks if r["ev"] >= 0.01]
    top = qualified[:15]
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Always write docs/data.json so the GitHub Pages web app stays populated & fresh
    DOCS_DIR.mkdir(exist_ok=True)
    OUT_DOCS_DATA.write_text(json.dumps({
        "updated_utc": now_utc,
        "today_et": today_et,
        "slate_date": latest_found if is_stale else (top[0]["iso_date"] if top else today_et),
        "stale_lines": is_stale,
        "latest_date_found": latest_found,
        "picks": top,
    }, indent=2), encoding="utf-8")

    # Never log stale previous-day lines into live picks log
    if is_stale:
        OUT_PICKS.write_text(json.dumps({
            "model": LIVE_MODEL_NAME,
            "features": LIVE_FEATS,
            "l2": LIVE_L2,
            "weights": [round(wi, 5) for wi in w],
            "trained_rows": len(ds),
            "stale_lines": True,
            "today_et": today_et,
            "latest_date_found": latest_found,
            "logged_new": 0,
            "picks": [],
            "top": [],
        }, indent=2), encoding="utf-8")
        msg = (
            "## NBA Points Singles — Waiting for Lines\n\n"
            f"> ⚠️ **The lines haven't been posted yet.** No upcoming games (`>= {today_et}` ET) were found "
            f"in `data/lines_latest.json` (most recent date found: `{latest_found}`).\n"
            "> Previous-day lines were skipped so no stale picks were shown or logged. "
            "Re-run **Pre-game PTS refresh** closer to tipoff once DraftKings/FanDuel post today's PTS lines.\n"
        )
        print(msg)
        summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary_path:
            with open(summary_path, "a", encoding="utf-8") as sf:
                sf.write(msg)
        return 0

    logged_new = _log_picks(qualified, now_utc)
    OUT_PICKS.write_text(json.dumps({
        "model": LIVE_MODEL_NAME,
        "features": LIVE_FEATS,
        "l2": LIVE_L2,
        "weights": [round(wi, 5) for wi in w],
        "trained_rows": len(ds),
        "logged_new": logged_new,
        "picks": picks,
        "top": top,
    }, indent=2), encoding="utf-8")

    updated_gmt8 = datetime.now(GMT8).strftime("%Y-%m-%d %H:%M GMT+8")
    md = [
        f"## Today's Top NBA Points Picks ({updated_gmt8})",
        "",
    ]
    if not top:
        md.append("_No high-value points picks met the minimum edge threshold on today's slate._")
    else:
        md.append(
            "| Player | Team | Points Line | Bet | Odds (Book) | Our Win Chance | Sportsbook Chance | "
            "Expected Profit | Recent Shot Load | Missing Teammate Pts | Lopsided Game (Starter) |"
        )
        md.append("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in top:
            px = f"{dec(r['price']):.2f}"
            md.append(
                f"| {r['player']} | {r['team']} | {r['line']:g} | **{r['side']}** | {px} ({r['book']}) "
                f"| {r['model_p']:.1%} | {r['mkt_p']:.1%} | {r['ev']:+.1%} | {r['usg_trend']:+.3f} "
                f"| {r['missing_pts']:.1f} | {r['blowout_star']:.1f} |"
            )
    text = "\n".join(md) + "\n"
    print(text)

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as sf:
            sf.write(text)
    return 0


def run_grade() -> int:
    """Grade logged picks in data/pts_picks_log.csv against final box scores and closing PTS lines."""
    import os
    if not PICKS_LOG.exists():
        print(f"No {PICKS_LOG} yet; nothing to grade.")
        OUT_GRADE.write_text(json.dumps({
            "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "total": 0, "wins": 0, "losses": 0, "pushes": 0, "dnp": 0, "pending": 0,
            "win_rate": None, "units": 0.0, "roi": None,
            "avg_clv_same_line": None, "avg_line_move_in_favor": None, "picks": [],
        }, indent=2), encoding="utf-8")
        return 0

    with open(PICKS_LOG, newline="", encoding="utf-8") as f:
        logged = list(csv.DictReader(f))

    # Box scores keyed by (game_date_et, team, norm(player))
    box: dict[tuple[str, str, str], dict] = {}
    if GAMES_CSV.exists():
        with open(GAMES_CSV, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = (r.get("game_date_et", ""), r.get("team", ""), norm(r.get("player", "")))
                try:
                    mn = float(r.get("min") or 0)
                except ValueError:
                    mn = 0.0
                try:
                    pts = float(r.get("pts") or 0)
                except ValueError:
                    pts = 0.0
                box[key] = {"dnp": r.get("dnp") == "1" or mn <= 0.0, "min": mn, "pts": pts}

    closing = load_lines_pts() if LINES_CSV.exists() else {}

    wins = losses = pushes = dnp_n = pending = 0
    units = 0.0
    clv_vals: list[float] = []
    move_vals: list[float] = []
    graded_rows: list[dict] = []

    for r in logged:
        gd = _to_iso_date(r.get("game_date", ""))
        team = r.get("team", "")
        player = r.get("player", "")
        side = r.get("side", "").upper()
        try:
            line = float(r["line"])
            price = float(r["price"])
            pick_dec = dec(price)
        except (KeyError, ValueError, TypeError):
            continue

        key = (gd, team, norm(player))
        b = box.get(key)
        cl = closing.get(key)

        clv_same = None
        line_move_favor = None
        if cl is not None:
            close_line = cl["line"]
            line_move_favor = (close_line - line) if side == "OVER" else (line - close_line)
            move_vals.append(line_move_favor)
            if close_line == line:
                fair_close = cl["fair_o"] if side == "OVER" else (1.0 - cl["fair_o"])
                clv_same = fair_close * pick_dec - 1.0
                clv_vals.append(clv_same)

        actual_pts = None
        profit = None
        if b is None:
            status = "PENDING"
            pending += 1
        elif b["dnp"]:
            status = "DNP"
            dnp_n += 1
        else:
            actual_pts = b["pts"]
            if actual_pts == line:
                status = "PUSH"
                pushes += 1
                profit = 0.0
            elif (side == "OVER" and actual_pts > line) or (side == "UNDER" and actual_pts < line):
                status = "WIN"
                wins += 1
                profit = pick_dec - 1.0
                units += profit
            else:
                status = "LOSS"
                losses += 1
                profit = -1.0
                units -= 1.0

        graded_rows.append({
            "game_date": gd,
            "team": team,
            "player": player,
            "line": line,
            "side": side,
            "price": int(round(price)),
            "book": r.get("book", ""),
            "ev": float(r["ev"]) if r.get("ev") not in (None, "") else None,
            "actual_pts": actual_pts,
            "status": status,
            "units": round(profit, 3) if profit is not None else None,
            "close_line": cl["line"] if cl else None,
            "clv_same_line": round(clv_same, 4) if clv_same is not None else None,
            "line_move_in_favor": round(line_move_favor, 2) if line_move_favor is not None else None,
        })

    decided = wins + losses
    graded_n = wins + losses + pushes
    wr = round(wins / decided, 4) if decided else None
    roi = round(units / graded_n, 4) if graded_n else None
    avg_clv = round(sum(clv_vals) / len(clv_vals), 4) if clv_vals else None
    avg_move = round(sum(move_vals) / len(move_vals), 3) if move_vals else None

    report = {
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total": len(graded_rows),
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "dnp": dnp_n,
        "pending": pending,
        "win_rate": wr,
        "units": round(units, 2),
        "roi": roi,
        "clv_samples": len(clv_vals),
        "avg_clv_same_line": avg_clv,
        "avg_line_move_in_favor": avg_move,
        "picks": graded_rows,
    }
    OUT_GRADE.write_text(json.dumps(report, indent=2), encoding="utf-8")

    wr_s = f"{wr:.1%}" if wr is not None else "—"
    roi_s = f"{roi:+.2%}" if roi is not None else "—"
    clv_s = f"{avg_clv:+.2%}" if avg_clv is not None else "—"
    move_s = f"{avg_move:+.2f}" if avg_move is not None else "—"
    updated_gmt8 = datetime.now(GMT8).strftime("%Y-%m-%d %H:%M GMT+8")
    md = [
        "",
        f"## PTS Singles — Running Grade & CLV Tracker ({updated_gmt8})",
        "",
        "| Record (W-L-P) | DNP | Pending | Win Rate | Units | ROI | Avg CLV (same line) | Avg Line Move |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| {wins}-{losses}-{pushes} | {dnp_n} | {pending} | {wr_s} | {units:+.2f}u | {roi_s} | {clv_s} | {move_s} |",
        "",
    ]
    recent = graded_rows[-15:]
    if recent:
        md.append("| Date | Player | Team | Pick | Odds | Actual | Status | Close | CLV |")
        md.append("|---|---|---|---:|---:|---:|---|---:|---:|")
        for g in reversed(recent):
            act_s = f"{g['actual_pts']:g}" if g["actual_pts"] is not None else "—"
            cl_s = f"{g['close_line']:g}" if g["close_line"] is not None else "—"
            c_s = f"{g['clv_same_line']:+.2%}" if g["clv_same_line"] is not None else "—"
            md.append(
                f"| {g['game_date']} | {g['player']} | {g['team']} | {g['side']} {g['line']:g} | "
                f"{dec(g['price']):.2f} | {act_s} | {g['status']} | {cl_s} | {c_s} |"
            )
    text = "\n".join(md) + "\n"
    print(text)

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as sf:
            sf.write(text)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backtest", action="store_true", help="run strict walk-forward PTS backtest")
    ap.add_argument("--predict", action="store_true", help="score live PTS lines and write Actions Summary")
    ap.add_argument("--grade", action="store_true", help="grade logged PTS picks and compute CLV")
    args = ap.parse_args()
    if args.grade:
        return run_grade()
    if args.predict:
        return run_predict()
    return run_backtest()


if __name__ == "__main__":
    raise SystemExit(main())
