#!/usr/bin/env python3
"""Multi-market (PRA, REB, AST) NBA main-line singles model & honest collector.

Pure Python standard library (zero external ML dependencies).
Reuses the leak-free chronological walk-forward framework and math helpers
from scripts/pts_model.py.

Honesty guard:
  DraftKings/FanDuel closing-line logging for PRA, REB, and AST starts fresh,
  so this script will NOT fabricate model edge before enough closing lines exist.
  Once >= MIN_DAYS (15) and >= MIN_ROWS (300) matched closing lines for a market
  are stored in data/lines_history.csv, --predict automatically switches that
  market to the market-anchored residual logistic regression and logs +EV picks.

  While collecting, it still populates every player's Over/Under line, prices,
  fair market probability, L10 average, last 5 games, and season H2H into
  data/<mk>_picks_latest.json and docs/data.json so the dashboard displays all
  four markets (PTS, PRA, REB, AST) for every player.

Usage:
  python3 scripts/props_model.py --predict
  python3 scripts/props_model.py --grade
"""
from __future__ import annotations

import argparse
import csv
import json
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
SCHEDULE_CSV = DATA / "schedule.csv"
DOCS_DATA = Path("docs") / "data.json"
INJ_OFFICIAL_LATEST = DATA / "injuries_official_latest.csv"
INJ_ESPN_LATEST = DATA / "injuries_latest.csv"

ESPN_TEAM_MAP = {
    "Atlanta Hawks": "ATL",
    "Boston Celtics": "BOS",
    "Brooklyn Nets": "BKN",
    "Charlotte Hornets": "CHA",
    "Chicago Bulls": "CHI",
    "Cleveland Cavaliers": "CLE",
    "Dallas Mavericks": "DAL",
    "Denver Nuggets": "DEN",
    "Detroit Pistons": "DET",
    "Golden State Warriors": "GS",
    "Houston Rockets": "HOU",
    "Indiana Pacers": "IND",
    "LA Clippers": "LAC",
    "Los Angeles Clippers": "LAC",
    "Los Angeles Lakers": "LAL",
    "Memphis Grizzlies": "MEM",
    "Miami Heat": "MIA",
    "Milwaukee Bucks": "MIL",
    "Minnesota Timberwolves": "MIN",
    "New Orleans Pelicans": "NO",
    "New York Knicks": "NY",
    "Oklahoma City Thunder": "OKC",
    "Orlando Magic": "ORL",
    "Philadelphia 76ers": "PHI",
    "Phoenix Suns": "PHX",
    "Portland Trail Blazers": "POR",
    "Sacramento Kings": "SAC",
    "San Antonio Spurs": "SA",
    "Toronto Raptors": "TOR",
    "Utah Jazz": "UTAH",
    "Washington Wizards": "WSH",
}
LONG_TERM_KEYWORDS = (
    "out for the season",
    "out for season",
    "season-ending",
    "season ending",
    "indefinitely",
    "torn",
    "surgery",
    "acl",
    "achilles",
    "fracture",
    "broken",
    "meniscus",
    "suspension",
    "suspended",
)

MIN_DAYS = 15
MIN_ROWS = 300
LIVE_L2 = 50.0

LOG_COLS = [
    "logged_utc", "game_date", "team", "player", "line", "side",
    "price", "book", "model_p", "mkt_p", "ev", "usg_trend", "model",
]

MARKET_SPECS = {
    "pra": {"label": "PRA", "stat_name": "Points + Rebounds + Assists", "league_rate": 0.72},
    "reb": {"label": "REB", "stat_name": "Rebounds", "league_rate": 0.19},
    "ast": {"label": "AST", "stat_name": "Assists", "league_rate": 0.11},
}


def stat_value(row: dict, market: str) -> float:
    pts = float(row.get("pts") or 0)
    reb = float(row.get("reb") or 0)
    ast = float(row.get("ast") or 0)
    if market == "pra":
        return pts + reb + ast
    if market == "reb":
        return reb
    if market == "ast":
        return ast
    return pts


def load_lines_market(market: str) -> dict[tuple[str, str, str], dict]:
    snaps: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    if not LINES_CSV.exists():
        return {}
    with open(LINES_CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("market") != market:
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
        close_ts = lst[-1]["ts"]
        close_rows = [x for x in lst if x["ts"] == close_ts]
        close_line = close_rows[-1]["line"]
        same_line_close = [x for x in close_rows if x["line"] == close_line]
        if not same_line_close:
            continue
        best_pair = min(same_line_close, key=lambda x: 1.0 / x["o_dec"] + 1.0 / x["u_dec"])
        best_o = max(same_line_close, key=lambda x: x["o_dec"])
        best_u = max(same_line_close, key=lambda x: x["u_dec"])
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
            "close_ts": close_ts,
        }
    return out


def build_dataset(market: str, lines_map: dict[tuple[str, str, str], dict]) -> list[dict]:
    if not lines_map or not GAMES_CSV.exists():
        return []
    inj_out = pm.load_injuries_out(include_latest=False)
    by_date: dict[str, list[dict]] = defaultdict(list)
    with open(GAMES_CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["season_type"] not in ("2", "3", "5"):
                continue
            by_date[r["game_date_et"]].append(r)

    p_hist = defaultdict(lambda: deque(maxlen=25))  # (stat, min, fga, fta, starter)
    p_szn: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])  # g, min, stat
    team_margin_hist = defaultdict(lambda: deque(maxlen=15))
    cur_season: str | None = None
    dataset: list[dict] = []

    for gdate in sorted(by_date.keys()):
        day_rows = by_date[gdate]
        season_y = day_rows[0]["season_year"]
        cur_season = season_y

        for r in day_rows:
            if r["dnp"] == "1":
                continue
            try:
                actual_min = float(r["min"] or 0)
                if actual_min <= 0:
                    continue
                actual_stat = stat_value(r, market)
            except ValueError:
                continue
            pn = norm(r["player"])
            ln = lines_map.get((gdate, r["team"], pn))
            if ln is None:
                continue
            line = ln["line"]
            if actual_stat == line:
                continue
            hist = list(p_hist[pn])
            if len(hist) < 3:
                continue

            l5, l20 = hist[-5:], hist[-20:]

            def usg(sub):
                tm = sum(x[1] for x in sub)
                return sum(x[2] + 0.44 * x[3] for x in sub) / tm if tm > 0 else 0.0

            f_usg_l5_l20 = usg(l5) - usg(l20)
            missing_stat = 0.0
            for t_pn in inj_out.get((gdate, r["team"]), ()):
                if t_pn == pn:
                    continue
                t_szn = p_szn.get((t_pn, season_y))
                if t_szn and t_szn[0] >= 3 and t_szn[1] >= 30:
                    missing_stat += t_szn[2] / t_szn[0]
            starter_l5 = sum(x[4] for x in l5) / len(l5)
            opp = r["opp"]
            if team_margin_hist[r["team"]] and team_margin_hist[opp]:
                f_blowout_star = abs(
                    sum(team_margin_hist[r["team"]]) / len(team_margin_hist[r["team"]])
                    - sum(team_margin_hist[opp]) / len(team_margin_hist[opp])
                ) * starter_l5
            else:
                f_blowout_star = 0.0
            f_miss_x_starter = missing_stat * starter_l5

            dataset.append({
                "game_date": gdate,
                "logit_mkt": pm.logit(ln["fair_o"]),
                "f_usg_l5_l20": f_usg_l5_l20,
                "f_missing": missing_stat,
                "f_blowout_star": f_blowout_star,
                "f_miss_x_starter": f_miss_x_starter,
                "over_won": 1 if actual_stat > line else 0,
            })

        # Update state after scoring day
        by_tm_pts: dict[tuple[str, str], float] = defaultdict(float)
        for r in day_rows:
            if r["dnp"] == "1":
                continue
            try:
                mn = float(r["min"] or 0)
                if mn <= 0:
                    continue
                st_val = stat_value(r, market)
                pts = float(r.get("pts") or 0)
                fga = float(r.get("fga") or 0)
                fta = float(r.get("fta") or 0)
            except ValueError:
                continue
            pn = norm(r["player"])
            starter = 1.0 if r.get("starter") == "1" else 0.0
            p_hist[pn].append((st_val, mn, fga, fta, starter))
            s = p_szn[(pn, season_y)]
            s[0] += 1.0
            s[1] += mn
            s[2] += st_val
            by_tm_pts[(r["team"], r["opp"])] += pts
        for (tm, op), pts in by_tm_pts.items():
            if pts >= 70:
                team_margin_hist[tm].append(pts - by_tm_pts.get((op, tm), pts))

    return dataset


def _log_picks(market: str, picks: list[dict], now_utc: str) -> int:
    log_path = DATA / f"{market}_picks_log.csv"
    seen = set()
    if log_path.exists():
        with open(log_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                seen.add((r.get("game_date", ""), r.get("team", ""), norm(r.get("player", ""))))
    write_header = not log_path.exists()
    added = 0
    model_name = f"{market.upper()}: Market + f_usg_l5_l20 + f_missing + f_blowout_star + f_miss_x_starter"
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(LOG_COLS)
        for p in picks:
            k = (p["iso_date"], p["team"], norm(p["player"]))
            if k in seen:
                continue
            seen.add(k)
            w.writerow([
                now_utc, p["iso_date"], p["team"], p["player"], p["line"],
                p["side"], p["price"], p["book"], p["model_p"], p["mkt_p"],
                p["ev"], p["usg_trend"], model_name,
            ])
            added += 1
    return added


def _load_shared_context():
    inj_out = pm.load_injuries_out(include_latest=True)
    opp_map: dict[tuple[str, str], str] = {}
    if SCHEDULE_CSV.exists():
        with open(SCHEDULE_CSV, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                gd, h, a = r.get("game_date_et", ""), r.get("home", ""), r.get("away", "")
                if gd and h and a:
                    opp_map[(gd, h)] = a
                    opp_map[(gd, a)] = h

    p_logs = defaultdict(list)
    p_szn = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0.0])  # g, min, pts, reb, ast
    team_margin_hist = defaultdict(lambda: deque(maxlen=15))
    by_game_pts: dict[tuple[str, str, str], float] = defaultdict(float)
    latest_sy = None

    if GAMES_CSV.exists():
        with open(GAMES_CSV, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["season_type"] not in ("2", "3", "5") or r["dnp"] == "1":
                    continue
                try:
                    mn = float(r["min"] or 0)
                    if mn <= 0:
                        continue
                    pts = float(r.get("pts") or 0)
                    reb = float(r.get("reb") or 0)
                    ast = float(r.get("ast") or 0)
                    fga = float(r.get("fga") or 0)
                    fta = float(r.get("fta") or 0)
                    fgm = float(r.get("fgm") or 0)
                    tpm = float(r.get("tpm") or 0)
                    tpa = float(r.get("tpa") or 0)
                    ftm = float(r.get("ftm") or 0)
                except ValueError:
                    continue
                pn = norm(r["player"])
                sy = r["season_year"]
                st = 1.0 if r.get("starter") == "1" else 0.0
                p_logs[pn].append({
                    "date": r["game_date_et"],
                    "opp": r["opp"],
                    "home": r.get("home") == "1",
                    "min": round(mn, 1),
                    "pts": int(pts),
                    "reb": int(reb),
                    "ast": int(ast),
                    "pra": int(pts + reb + ast),
                    "fgm": int(fgm),
                    "fga": int(fga),
                    "tpm": int(tpm),
                    "tpa": int(tpa),
                    "ftm": int(ftm),
                    "fta": int(fta),
                    "starter": st,
                    "season_year": sy,
                })
                s = p_szn[(pn, sy)]
                s[0] += 1.0
                s[1] += mn
                s[2] += pts
                s[3] += reb
                s[4] += ast
                by_game_pts[(r["game_date_et"], r["team"], r["opp"])] += pts
                if latest_sy is None or sy > latest_sy:
                    latest_sy = sy

    for (gd, tm, op), pts in sorted(by_game_pts.items()):
        if pts >= 70:
            team_margin_hist[tm].append(pts - by_game_pts.get((gd, op, tm), pts))

    return inj_out, opp_map, p_logs, p_szn, team_margin_hist, latest_sy


def _stat_idx(market: str) -> int:
    return {"pts": 2, "reb": 3, "ast": 4}[market]


def run_predict() -> int:
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    today_et = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")

    if not LINES_LATEST.exists():
        print(f"No {LINES_LATEST}; skipping multi-market props.")
        return 0

    lines_data = json.loads(LINES_LATEST.read_text(encoding="utf-8"))
    all_players = lines_data.get("players") or []
    dated = [(pm._to_iso_date(p.get("d", "")), p) for p in all_players]
    upcoming = [p for gd, p in dated if gd >= today_et]
    if not upcoming:
        print(f"No upcoming lines (>= {today_et} ET); skipping multi-market props.")
        return 0

    inj_out, opp_map, p_logs, p_szn, team_margin_hist, latest_sy = _load_shared_context()
    summary_markets: dict[str, dict] = {}
    md = [""]

    for market, spec in MARKET_SPECS.items():
        players = [p for p in upcoming if p.get(market, {}).get("m")]
        lines_map = load_lines_market(market)
        ds = build_dataset(market, lines_map)
        days = sorted({r["game_date"] for r in ds})
        model_ready = len(days) >= MIN_DAYS and len(ds) >= MIN_ROWS

        w = means = stds = None
        if model_ready:
            xs_raw = [[1.0, r["logit_mkt"], r["f_usg_l5_l20"], r["f_missing"], r["f_blowout_star"], r["f_miss_x_starter"]] for r in ds]
            ys = [float(r["over_won"]) for r in ds]
            means, stds = pm.fit_standardizer(xs_raw)
            xs = pm.apply_standardizer(xs_raw, means, stds)
            w = pm.fit_logreg(xs, ys, l2=LIVE_L2)

        picks = []
        for p in players:
            parsed = []
            for row in p[market].get("m") or []:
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
            opp = opp_map.get((iso_date, team), "")
            logs = [g for g in p_logs.get(pn, []) if g["date"] < iso_date]
            l5, l10, l20 = logs[-5:], logs[-10:], logs[-20:]
            if len(l5) >= 3:
                usg_l5 = sum(g["fga"] + 0.44 * g["fta"] for g in l5) / max(sum(g["min"] for g in l5), 1.0)
                usg_l20 = sum(g["fga"] + 0.44 * g["fta"] for g in l20) / max(sum(g["min"] for g in l20), 1.0)
                starter_l5 = sum(g["starter"] for g in l5) / len(l5)
                stat_l10 = sum(g[market] for g in l10) / len(l10)
            else:
                usg_l5 = usg_l20 = starter_l5 = stat_l10 = 0.0
            f_usg_l5_l20 = usg_l5 - usg_l20

            missing_stat = 0.0
            for t_pn in inj_out.get((iso_date, team), ()):
                if t_pn == pn:
                    continue
                t_szn = p_szn.get((t_pn, latest_sy))
                if t_szn and t_szn[0] >= 3 and t_szn[1] >= 30:
                    if market == "pra":
                        tot = t_szn[2] + t_szn[3] + t_szn[4]
                    else:
                        tot = t_szn[_stat_idx(market)]
                    missing_stat += tot / t_szn[0]

            if opp and team_margin_hist[team] and team_margin_hist[opp]:
                f_blowout_star = abs(
                    sum(team_margin_hist[team]) / len(team_margin_hist[team])
                    - sum(team_margin_hist[opp]) / len(team_margin_hist[opp])
                ) * starter_l5
            else:
                f_blowout_star = 0.0
            f_miss_x_starter = missing_stat * starter_l5

            last5_games = [
                {k: v for k, v in g.items() if k not in ("starter", "season_year")}
                for g in l5
            ][::-1]
            h2h_match = next(
                (g for g in reversed(logs) if g["season_year"] == latest_sy and opp and g["opp"] == opp),
                None,
            )
            h2h_season = (
                {k: v for k, v in h2h_match.items() if k not in ("starter", "season_year")}
                if h2h_match else None
            )

            rec = {
                "date": p.get("d", ""),
                "iso_date": iso_date,
                "player": p.get("n", ""),
                "team": team,
                "opp": opp,
                "market": market,
                "line": line,
                "l10_avg": round(stat_l10, 1),
                "usg_trend": round(f_usg_l5_l20, 4),
                "missing_stat": round(missing_stat, 1),
                "blowout_star": round(f_blowout_star, 1),
                "last5": last5_games,
                "h2h_season": h2h_season,
            }
            if model_ready and w is not None and means is not None and stds is not None:
                x = [1.0, pm.logit(fair_o), f_usg_l5_l20, missing_stat, f_blowout_star, f_miss_x_starter]
                xs = pm.apply_standardizer([x], means, stds)[0]
                p_over = pm.sigmoid(sum(wi * xi for wi, xi in zip(w, xs)))
                ev_o = p_over * best_o[4] - 1.0
                ev_u = (1.0 - p_over) * best_u[5] - 1.0
                if ev_o >= ev_u:
                    side, price, book, prob, ev = "OVER", best_o[2], best_o[0], p_over, ev_o
                else:
                    side, price, book, prob, ev = "UNDER", best_u[3], best_u[0], 1.0 - p_over, ev_u
                rec.update({
                    "side": side,
                    "price": int(round(price)),
                    "over_price": int(round(best_o[2])),
                    "under_price": int(round(best_u[3])),
                    "over_book": best_o[0],
                    "under_book": best_u[0],
                    "book": book,
                    "model_p": round(prob, 4),
                    "mkt_p": round(fair_o if side == "OVER" else 1.0 - fair_o, 4),
                    "mkt_over_p": round(fair_o, 4),
                    "ev": round(ev, 4),
                })
            else:
                rec.update({
                    "side": "OVER" if fair_o >= 0.5 else "UNDER",
                    "collecting": True,
                    "price": int(round(best_o[2] if fair_o >= 0.5 else best_u[3])),
                    "over_price": int(round(best_o[2])),
                    "under_price": int(round(best_u[3])),
                    "over_book": best_o[0],
                    "under_book": best_u[0],
                    "book": best_pair[0],
                    "model_p": None,
                    "mkt_p": round(max(fair_o, 1.0 - fair_o), 4),
                    "mkt_over_p": round(fair_o, 4),
                    "ev": None,
                })
            picks.append(rec)

        if model_ready:
            picks.sort(key=lambda r: (-r["model_p"], -r["ev"]))
            qualified = [r for r in picks if r["ev"] >= 0.01]
            top = qualified[:20]
            logged_new = _log_picks(market, qualified, now_utc)
            md.append(f"## NBA {spec['label']} Picks — Live Model ({len(top)} shown)")
            md.append("")
        else:
            picks.sort(key=lambda r: (-abs(r["l10_avg"] - r["line"]), -r["mkt_p"]))
            top = picks[:30]
            logged_new = 0
            md.append(
                f"- **{spec['label']}**: {len(players)} lines logged (`{len(days)}/{MIN_DAYS}` days, `{len(ds)}/{MIN_ROWS}` matched rows — collecting closing lines before turning on EV)."
            )

        out_path = DATA / f"{market}_picks_latest.json"
        payload = {
            "updated_utc": now_utc,
            "market": market,
            "label": spec["label"],
            "model_ready": model_ready,
            "days_collected": len(days),
            "rows_collected": len(ds),
            "min_days": MIN_DAYS,
            "min_rows": MIN_ROWS,
            "logged_new": logged_new,
            "picks": picks,
            "top": top,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        summary_markets[market] = {
            "label": spec["label"],
            "model_ready": model_ready,
            "days_collected": len(days),
            "rows_collected": len(ds),
            "min_days": MIN_DAYS,
            "min_rows": MIN_ROWS,
            "count": len(picks),
            "picks": picks,
        }

    # Merge into docs/data.json without breaking existing PTS fields
    DOCS_DATA.parent.mkdir(exist_ok=True)
    docs_obj = {}
    if DOCS_DATA.exists():
        try:
            docs_obj = json.loads(DOCS_DATA.read_text(encoding="utf-8"))
        except Exception:
            docs_obj = {}
    docs_obj["markets"] = summary_markets
    docs_obj["team_context"] = build_team_context(docs_obj.get("slate_date", ""))
    docs_obj["game_meta"] = build_game_meta()
    DOCS_DATA.write_text(json.dumps(docs_obj, indent=2), encoding="utf-8")

    text = "\n".join(md) + "\n"
    print(text)
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as sf:
            sf.write(text)
    return 0


def _fmt_official_player(raw: str) -> str:
    import re
    s = (raw or "").strip()
    if "," in s:
        last, first = s.split(",", 1)
        s = f"{first.strip()} {last.strip()}".strip()
    # Fix PDF-glued suffixes like "Ernest UdehJr." -> "Ernest Udeh Jr."
    s = re.sub(r"([a-z])(Jr\.|Sr\.|II|III|IV|V)(?=\s|$)", r"\1 \2", s)
    return s


def _inj_dedup_key(name: str) -> str:
    import re
    return re.sub(r"[^a-z0-9]+", "", norm(name))


def _clean_reason(raw: str) -> str:
    s = (raw or "").strip()
    for prefix in ("Injury/Illness-", "Injury/Illness - ", "Personal-"):
        if s.startswith(prefix):
            s = s[len(prefix):]
    return s.replace("-", " - ").strip()


def _is_long_term(status: str, text: str, return_date: str, ref_date: str) -> bool:
    st = (status or "").lower()
    txt = (text or "").lower()
    if "suspension" in st or any(k in txt for k in LONG_TERM_KEYWORDS):
        return True
    if return_date and ref_date:
        try:
            d_ret = datetime.strptime(return_date[:10], "%Y-%m-%d").date()
            d_ref = datetime.strptime(ref_date[:10], "%Y-%m-%d").date()
            if (d_ret - d_ref).days >= 30:
                return True
        except ValueError:
            pass
    return False


def build_game_meta() -> dict[str, dict]:
    """Map 'YYYY-MM-DD|AWAY|HOME' and 'AWAY|HOME' to schedule metadata."""
    meta: dict[str, dict] = {}
    if not SCHEDULE_CSV.exists():
        return meta
    with open(SCHEDULE_CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            gd = (r.get("game_date_et") or "").strip()
            away = (r.get("away") or "").strip()
            home = (r.get("home") or "").strip()
            tip = (r.get("tipoff_utc") or "").strip()
            if not (away and home):
                continue
            entry = {"away": away, "home": home, "tipoff_utc": tip, "game_date": gd}
            if gd:
                meta[f"{gd}|{away}|{home}"] = entry
            meta[f"{away}|{home}"] = entry
    return meta


def build_team_context(slate_date: str = "") -> dict[str, dict]:
    """Build per-team Out (incl. long-term), Questionable, and Projected Starters."""
    ref_date = slate_date or datetime.now(ZoneInfo("America/New_York")).date().isoformat()
    # dedup_key -> record per team
    status_by_team: dict[str, dict[str, dict]] = defaultdict(dict)

    # 1. Load official NBA injury report first (highest authority for game-day status)
    if INJ_OFFICIAL_LATEST.exists():
        with open(INJ_OFFICIAL_LATEST, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                team = (r.get("team") or "").strip()
                name = _fmt_official_player(r.get("player_raw", ""))
                pn = _inj_dedup_key(name or r.get("player_norm", ""))
                if not team or not pn:
                    continue
                status = (r.get("status") or "").strip()
                reason = _clean_reason(r.get("reason", ""))
                status_by_team[team][pn] = {
                    "player": name,
                    "status": status,
                    "reason": reason,
                    "return_date": "",
                    "long_term": _is_long_term(status, reason, "", ref_date),
                    "source": "official",
                }

    # 2. Merge ESPN injuries (captures long-term / season-ending absentees & missing teams)
    if INJ_ESPN_LATEST.exists():
        with open(INJ_ESPN_LATEST, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                team_full = (r.get("team") or "").strip()
                team = ESPN_TEAM_MAP.get(team_full, team_full)
                name = (r.get("player") or "").strip()
                pn = _inj_dedup_key(name)
                if not team or not pn:
                    continue
                st_raw = (r.get("status") or "").strip()
                inj_type = (r.get("injury_type") or "").strip()
                detail = (r.get("detail") or "").strip()
                comment = (r.get("short_comment") or "").strip()
                ret_dt = (r.get("return_date") or "").strip()
                reason = " ".join(x for x in (inj_type, detail) if x).strip()
                lt = _is_long_term(st_raw, f"{reason} {comment}", ret_dt, ref_date)

                existing = status_by_team[team].get(pn)
                if existing:
                    # Enrich official entry with return_date / long_term flag if missing
                    if ret_dt and not existing["return_date"]:
                        existing["return_date"] = ret_dt
                    if lt:
                        existing["long_term"] = True
                    if not existing["reason"] and reason:
                        existing["reason"] = reason
                    continue

                if st_raw in ("Out", "Suspension"):
                    mapped_status = "Out"
                elif st_raw in ("Day-To-Day", "Questionable", "Doubtful"):
                    mapped_status = "Questionable"
                else:
                    continue

                status_by_team[team][pn] = {
                    "player": name,
                    "status": mapped_status,
                    "reason": reason or st_raw,
                    "return_date": ret_dt,
                    "long_term": lt,
                    "source": "espn",
                }

    # 3. Compute projected starters per team from most recent regular-season box scores
    games_by_team: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    if GAMES_CSV.exists():
        with open(GAMES_CSV, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("season_type") not in ("2", ""):
                    continue
                if r.get("season_year") and r["season_year"] < "2026":
                    continue
                team = (r.get("team") or "").strip()
                gd = (r.get("game_date_et") or "").strip()
                if not team or not gd:
                    continue
                games_by_team[team][gd].append(r)

    all_teams = sorted(set(status_by_team.keys()) | set(games_by_team.keys()))
    out_ctx: dict[str, dict] = {}
    for team in all_teams:
        out_list: list[dict] = []
        q_list: list[dict] = []
        out_norms: set[str] = set()
        q_norms: set[str] = set()
        for pn, info in sorted(status_by_team.get(team, {}).items(), key=lambda kv: (not kv[1]["long_term"], kv[1]["player"])):
            st = info["status"].lower()
            entry = {
                "player": info["player"],
                "reason": info["reason"],
                "return_date": info["return_date"],
                "long_term": bool(info["long_term"]),
            }
            if st == "out":
                out_list.append(entry)
                out_norms.add(pn)
            elif st in ("questionable", "doubtful"):
                entry["status"] = info["status"]
                q_list.append(entry)
                q_norms.add(pn)

        starters: list[dict] = []
        seen_starters: set[str] = set()
        recent_dates = sorted(games_by_team.get(team, {}).keys(), reverse=True)[:5]

        # Pass 1: most recent starters not listed Out
        for gd in recent_dates:
            rows = games_by_team[team][gd]
            for r in rows:
                if r.get("starter") != "1" or r.get("dnp") == "1":
                    continue
                name = (r.get("player") or "").strip()
                pn = norm(name)
                if not pn or pn in seen_starters or pn in out_norms:
                    continue
                starters.append({
                    "player": name,
                    "pos": (r.get("position") or "").strip(),
                    "questionable": pn in q_norms,
                })
                seen_starters.add(pn)
                if len(starters) == 5:
                    break
            if len(starters) == 5:
                break

        # Pass 2: if still < 5, fill with highest-minutes active players from recent games
        if len(starters) < 5 and recent_dates:
            min_sum: dict[str, float] = defaultdict(float)
            cnt: dict[str, int] = defaultdict(int)
            meta_p: dict[str, tuple[str, str]] = {}
            for gd in recent_dates:
                for r in games_by_team[team][gd]:
                    if r.get("dnp") == "1":
                        continue
                    try:
                        mn = float(r.get("min") or 0)
                    except ValueError:
                        mn = 0.0
                    if mn <= 0:
                        continue
                    name = (r.get("player") or "").strip()
                    pn = norm(name)
                    if not pn or pn in seen_starters or pn in out_norms:
                        continue
                    min_sum[pn] += mn
                    cnt[pn] += 1
                    meta_p[pn] = (name, (r.get("position") or "").strip())
            for pn, _ in sorted(min_sum.items(), key=lambda kv: kv[1] / max(1, cnt[kv[0]]), reverse=True):
                name, pos = meta_p[pn]
                starters.append({"player": name, "pos": pos, "questionable": pn in q_norms})
                seen_starters.add(pn)
                if len(starters) == 5:
                    break

        out_ctx[team] = {
            "out": out_list,
            "questionable": q_list,
            "projected_starters": starters,
        }
    return out_ctx


def run_grade() -> int:
    box: dict[tuple[str, str, str], dict] = {}
    if GAMES_CSV.exists():
        with open(GAMES_CSV, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = (r.get("game_date_et", ""), r.get("team", ""), norm(r.get("player", "")))
                try:
                    mn = float(r.get("min") or 0)
                    pts = float(r.get("pts") or 0)
                    reb = float(r.get("reb") or 0)
                    ast = float(r.get("ast") or 0)
                except ValueError:
                    mn = pts = reb = ast = 0.0
                box[key] = {"dnp": r.get("dnp") == "1" or mn <= 0.0, "pra": pts + reb + ast, "reb": reb, "ast": ast}

    for market in MARKET_SPECS:
        log_path = DATA / f"{market}_picks_log.csv"
        out_grade = DATA / f"{market}_grade.json"
        if not log_path.exists():
            out_grade.write_text(json.dumps({
                "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "market": market, "total": 0, "wins": 0, "losses": 0, "pushes": 0, "dnp": 0, "pending": 0,
                "win_rate": None, "units": 0.0, "roi": None, "picks": [],
            }, indent=2), encoding="utf-8")
            continue
        with open(log_path, newline="", encoding="utf-8") as f:
            logged = list(csv.DictReader(f))
        closing = load_lines_market(market)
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
            actual = profit = None
            if b is None:
                status = "PENDING"
                pending += 1
            elif b["dnp"]:
                status = "DNP"
                dnp_n += 1
            else:
                actual = b[market]
                if actual == line:
                    status = "PUSH"
                    pushes += 1
                    profit = 0.0
                elif (side == "OVER" and actual > line) or (side == "UNDER" and actual < line):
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
                "side": side, "price": int(round(price)), "actual": actual,
                "status": status, "units": round(profit, 3) if profit is not None else None,
                "close_line": cl["line"] if cl else None,
            })
        decided = wins + losses
        graded_n = decided + pushes
        out_grade.write_text(json.dumps({
            "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "market": market, "total": len(graded), "wins": wins, "losses": losses,
            "pushes": pushes, "dnp": dnp_n, "pending": pending,
            "win_rate": round(wins / decided, 4) if decided else None,
            "units": round(units, 2),
            "roi": round(units / graded_n, 4) if graded_n else None,
            "picks": graded,
        }, indent=2), encoding="utf-8")
        print(f"{market.upper()} graded: {wins}-{losses}-{pushes} ({pending} pending, {units:+.2f}u)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predict", action="store_true")
    ap.add_argument("--grade", action="store_true")
    args = ap.parse_args()
    if args.grade:
        return run_grade()
    return run_predict()


if __name__ == "__main__":
    raise SystemExit(main())
