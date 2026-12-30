"""Sportsbook lines: points (PTS) lines for every player in the next games.

Source: PropLine (https://prop-line.com), free plan, 1,000 requests a day. Needs a free key in the
environment variable PROPLINE_API_KEY (on GitHub: a repository secret). Books used: DraftKings and FanDuel
(lines are nearly identical across popular books, and both post alternate lines).

What it does
  1. lists the upcoming NBA games,
  2. for each game asks for the points lines from those books (one request per game),
  3. matches the players to projections_latest.json, or falls back to schedule.csv + player_games.csv,
  4. writes data/lines_latest.json (compact) and data/lines_health.json.

Run:  python scripts/lines.py            (games whose lines were already found are reused from data/lines_cache.json)
      python scripts/lines.py --refresh  (ignore the cache and ask for every game again)
Exit code is 1 when anything is wrong, so the workflow shows red.
"""
import csv
import json
import math
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

DATA = Path("data")
PROJECTIONS = DATA / "projections_latest.json"
SCHEDULE_CSV = DATA / "schedule.csv"
GAMES_CSV = DATA / "player_games.csv"
OUT = DATA / "lines_latest.json"
HISTORY = DATA / "lines_history.csv"
HEALTH = DATA / "lines_health.json"
CACHE = DATA / "lines_cache.json"

BASE = "https://api.prop-line.com/v1"
DUNKAPI_BASE = "https://mcp.dunkapi.com/v1"
SPORT = "basketball_nba"
MARKETS = {
    "player_points": "pts",
    "player_rebounds": "reb",
    "player_assists": "ast",
    "player_points_rebounds_assists": "pra",
}
MARKET_KEYS = tuple(MARKETS.values())
BOOKS = ["draftkings", "fanduel"]
MAX_EVENTS = 20
MIN_PLAYERS_TO_CACHE = 8       # a game's lines are kept (and not asked for again) once at least this many players have lines
LOOKAHEAD_HOURS = 60
MIN_MATCH_SHARE = 0.5          # warn when fewer than this share of book players are matched to ours
GMT8 = timezone(timedelta(hours=8))

TEAM_CODES = {
    "Atlanta Hawks": "ATL", "Boston Celtics": "BOS", "Brooklyn Nets": "BKN", "Charlotte Hornets": "CHA",
    "Chicago Bulls": "CHI", "Cleveland Cavaliers": "CLE", "Dallas Mavericks": "DAL", "Denver Nuggets": "DEN",
    "Detroit Pistons": "DET", "Golden State Warriors": "GS", "Houston Rockets": "HOU", "Indiana Pacers": "IND",
    "LA Clippers": "LAC", "Los Angeles Clippers": "LAC", "Los Angeles Lakers": "LAL", "LA Lakers": "LAL",
    "Memphis Grizzlies": "MEM", "Miami Heat": "MIA", "Milwaukee Bucks": "MIL", "Minnesota Timberwolves": "MIN",
    "New Orleans Pelicans": "NO", "New York Knicks": "NY", "Oklahoma City Thunder": "OKC", "Orlando Magic": "ORL",
    "Philadelphia 76ers": "PHI", "Phoenix Suns": "PHX", "Portland Trail Blazers": "POR", "Sacramento Kings": "SAC",
    "San Antonio Spurs": "SA", "Toronto Raptors": "TOR", "Utah Jazz": "UTAH", "Washington Wizards": "WSH",
}


class LinesError(Exception):
    pass


def log(msg=""):
    print(msg, flush=True)


def stamp(now):
    d = now.astimezone(GMT8)
    return d.strftime("%d/%m/%Y %H:%M") + " GMT+8"


def norm(name):
    """Name used to match players between the book and ESPN: no accents, punctuation, suffixes or team tags."""
    s = unicodedata.normalize("NFKD", str(name))
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return " ".join(t for t in s.split() if t not in {"jr", "sr", "ii", "iii", "iv", "v"})


def et_date(iso_utc):
    from zoneinfo import ZoneInfo
    dt = datetime.fromisoformat(str(iso_utc).replace("Z", "+00:00"))
    return dt.astimezone(ZoneInfo("America/New_York")).date()


# ---------- the web call ----------

QUOTA = {"remaining": None, "limit": None}


def api(path, params=None, key=None):
    url = BASE + path + (("?" + urllib.parse.urlencode(params)) if params else "")
    req = urllib.request.Request(url, headers={"X-API-Key": key, "User-Agent": "nba-props/1.0", "Accept": "application/json"})
    last = None
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                for name, field in (("X-Daily-Remaining", "remaining"), ("X-Daily-Limit", "limit")):
                    v = r.headers.get(name)
                    if v is not None and v.isdigit():
                        QUOTA[field] = int(v)
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:200]
            if e.code == 401:
                raise LinesError("the PropLine key was rejected (401). Check the PROPLINE_API_KEY secret")
            if e.code == 429:
                raise LinesError(f"PropLine daily request limit reached (429): {body}")
            if e.code >= 500 and attempt == 0:
                last = f"{e.code} {body}"
                time.sleep(3)
                continue
            raise LinesError(f"PropLine returned {e.code} for {path}: {body}")
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last = str(e)
            if attempt == 0:
                time.sleep(3)
                continue
            raise LinesError(f"could not reach PropLine ({last})")
    raise LinesError(f"PropLine request failed: {last}")


# ---------- reading the answer ----------

def parse_odds(odds):
    """-> {(player_norm, 'pts'|'pra', book, point): {'o': price, 'u': price, 'type': 'main'|'alt', 'name': display}}"""
    found = {}
    for bk in odds.get("bookmakers") or []:
        book = bk.get("key")
        for m in bk.get("markets") or []:
            mk = MARKETS.get(m.get("key"))
            if not mk:
                continue
            mtype = m.get("line_type") or "main"
            for o in m.get("outcomes") or []:
                player = o.get("description") or m.get("description")
                side = str(o.get("name") or "").strip().lower()
                point, price = o.get("point"), o.get("price")
                if not player or side not in ("over", "under") or point is None or price is None:
                    continue
                try:
                    point, price = float(point), int(round(float(price)))
                except (TypeError, ValueError):
                    continue
                typ = "main" if (o.get("line_type") or mtype) == "main" else "alt"
                rec = found.setdefault((norm(player), mk, book, point), {"o": None, "u": None, "type": typ, "name": re.sub(r"\s*\([^)]*\)\s*$", "", str(player))})
                rec["o" if side == "over" else "u"] = price
                if typ == "main":
                    rec["type"] = "main"
    return found


def describe(odds):
    """Short description of the structure, used when nothing could be read (so the shape can be fixed)."""
    try:
        bk = (odds.get("bookmakers") or [{}])[0]
        m = (bk.get("markets") or [{}])[0]
        o = (m.get("outcomes") or [{}])[0]
        return (f"top keys {sorted(odds.keys())[:12]}; book keys {sorted(bk.keys())[:12]}; "
                f"market keys {sorted(m.keys())[:12]}; outcome keys {sorted(o.keys())[:14]}")
    except Exception as e:
        return f"unreadable structure ({e})"


# ---------- history, for grading our numbers against real results ----------

HISTORY_COLS = ["fetched_utc", "game_date", "team", "opp", "player", "market", "book", "line", "over_price", "under_price",
                "our_p_over", "our_p_under", "our_mean", "our_median", "p_play", "p_appear"]


def _cdf(c, k):
    return 0.0 if k < 0 else (1.0 if k >= len(c) else c[k])


def append_history(now, players, proj_by_key, opp_by_game_team=None):
    """One row per book main line, with what our model said at that moment. Machine file: ISO dates."""
    new = not HISTORY.exists()
    n = 0
    opp_by_game_team = opp_by_game_team or {}
    with open(HISTORY, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(HISTORY_COLS)
        for p in players:
            iso = datetime.strptime(p["d"], "%d/%m/%Y").strftime("%Y-%m-%d")
            pr = proj_by_key.get((p["d"], p["t"], p["n"])) if proj_by_key else None
            opp = pr["opp"] if pr else opp_by_game_team.get((p["d"], p["t"]), "")
            for mk in MARKET_KEYS:
                if mk not in p:
                    continue
                if pr and mk in pr and "cdf" in pr[mk]:
                    c = pr[mk]["cdf"]
                    for book, point, over, under in p[mk]["m"]:
                        fl = math.floor(point)
                        # push-consistent on whole-number lines: both sides are "given it does not push"
                        if point != fl:
                            p_under, p_over = _cdf(c, fl), 1.0 - _cdf(c, fl)
                        else:
                            push = _cdf(c, fl) - _cdf(c, fl - 1)
                            if push >= 1.0:
                                continue
                            p_under, p_over = _cdf(c, fl - 1) / (1 - push), (1.0 - _cdf(c, fl)) / (1 - push)
                        w.writerow([now.strftime("%Y-%m-%dT%H:%M:%SZ"), iso, p["t"], opp, p["n"], mk, book, point, over, under,
                                    round(p_over, 4), round(p_under, 4), pr[mk]["mean"], pr[mk]["p50"],
                                    pr.get("p_play", 1.0), pr.get("p_appear", pr.get("p_play", 1.0))])
                        n += 1
                else:
                    for book, point, over, under in p[mk]["m"]:
                        w.writerow([now.strftime("%Y-%m-%dT%H:%M:%SZ"), iso, p["t"], opp, p["n"], mk, book, point, over, under,
                                    "", "", "", "", "", ""])
                        n += 1
    return n


# ---------- fallback roster lookup when projections_latest.json is absent ----------

def build_ours_from_csv():
    """Build (ours_by_game, opp_by_game_team) from data/schedule.csv + data/player_games.csv."""
    if not SCHEDULE_CSV.exists():
        raise LinesError(f"{SCHEDULE_CSV} is missing (and {PROJECTIONS} is missing)")
    if not GAMES_CSV.exists():
        raise LinesError(f"{GAMES_CSV} is missing (and {PROJECTIONS} is missing)")

    # Keep each player's most recent team and display name from player_games.csv
    latest_by_player = {}
    with open(GAMES_CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            name = (r.get("player") or "").strip()
            team = (r.get("team") or "").strip()
            gdate = (r.get("game_date_et") or "").strip()
            if not name or not team or not gdate:
                continue
            pn = norm(name)
            prev = latest_by_player.get(pn)
            if prev is None or gdate >= prev[0]:
                latest_by_player[pn] = (gdate, team, name)

    roster_by_team = {}
    for pn, (_gdate, team, name) in latest_by_player.items():
        roster_by_team.setdefault(team, {})[pn] = name

    ours_by_game = {}
    opp_by_game_team = {}
    with open(SCHEDULE_CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            gdate_iso = (r.get("game_date_et") or "").strip()
            home = (r.get("home") or "").strip()
            away = (r.get("away") or "").strip()
            if not gdate_iso or not home or not away:
                continue
            try:
                gd = datetime.strptime(gdate_iso, "%Y-%m-%d").strftime("%d/%m/%Y")
            except ValueError:
                continue
            game_map = {}
            for team, opp in ((home, away), (away, home)):
                opp_by_game_team[(gd, team)] = opp
                for pn, name in roster_by_team.get(team, {}).items():
                    game_map[pn] = {"name": name, "team": team, "opp": opp, "game_date": gd}
            ours_by_game[(gd, home, away)] = game_map
    return ours_by_game, opp_by_game_team


# ---------- cache: games whose lines we already have are not asked for again ----------

def load_cache():
    try:
        c = json.loads(CACHE.read_text(encoding="utf-8"))
        return c if isinstance(c, dict) else {}
    except Exception:
        return {}


def save_cache(cache):
    DATA.mkdir(exist_ok=True)
    CACHE.write_text(json.dumps(cache, separators=(",", ":")), encoding="utf-8")


# ---------- main ----------

def run(key, now=None, api_fn=None, refresh=False):
    api_fn = api_fn or api
    cache = {} if refresh else load_cache()
    new_cache, fresh_keys, games_cached = {}, set(), 0
    now = now or datetime.now(timezone.utc)
    errors, warnings = [], []
    proj_by_key = {}
    opp_by_game_team = {}
    if PROJECTIONS.exists():
        proj = json.loads(PROJECTIONS.read_text(encoding="utf-8"))
        ours_by_game = {}
        for p in proj["players"]:
            ours_by_game.setdefault((p["game_date"], p["team"] if p["home"] else p["opp"], p["opp"] if p["home"] else p["team"]), {})[norm(p["name"])] = p
            proj_by_key[(p["game_date"], p["team"], p["name"])] = p
            opp_by_game_team[(p["game_date"], p["team"])] = p["opp"]
    else:
        log(f"Note: {PROJECTIONS} not found; building roster lookup from {SCHEDULE_CSV} + {GAMES_CSV}")
        ours_by_game, opp_by_game_team = build_ours_from_csv()

    events = api_fn("/sports/" + SPORT + "/events", None, key)
    if not isinstance(events, list):
        raise LinesError(f"unexpected events answer: {str(events)[:150]}")
    horizon = now + timedelta(hours=LOOKAHEAD_HOURS)
    upcoming = []
    for e in events:
        try:
            t = datetime.fromisoformat(str(e["commence_time"]).replace("Z", "+00:00"))
        except Exception:
            continue
        if now - timedelta(minutes=1) <= t <= horizon:
            upcoming.append((t, e))
    upcoming.sort(key=lambda x: x[0])
    upcoming = upcoming[:MAX_EVENTS]
    log(f"PropLine lists {len(events)} NBA events, {len(upcoming)} start in the next {LOOKAHEAD_HOURS} hours")

    out_players, unmatched, book_players, matched_players, games_matched, requests = {}, [], 0, 0, 0, 1
    for t, e in upcoming:
        home, away = TEAM_CODES.get(e.get("home_team")), TEAM_CODES.get(e.get("away_team"))
        if not home or not away:
            warnings.append(f"unknown team name in event {e.get('id')}: {e.get('home_team')} / {e.get('away_team')}")
            continue
        d = et_date(e["commence_time"])
        ours = None
        for off in (0, -1, 1):
            gd = (d + timedelta(days=off)).strftime("%d/%m/%Y")
            if (gd, home, away) in ours_by_game:
                ours, game_date = ours_by_game[(gd, home, away)], gd
                break
        if ours is None:
            warnings.append(f"no projections for {away} at {home} on {d.strftime('%d/%m/%Y')} (lines skipped)")
            continue
        eid = str(e["id"])
        cached = cache.get(eid)
        if cached and cached.get("game_date") == game_date and cached.get("markets") == list(MARKET_KEYS) and cached.get("players"):
            for ent in cached["players"]:
                out_players[(ent["d"], ent["t"], ent["n"])] = ent
            games_matched += 1
            games_cached += 1
            new_cache[eid] = cached
            continue
        before = set(out_players)
        odds = api_fn(f"/sports/{SPORT}/events/{e['id']}/odds", {"markets": ",".join(MARKETS), "bookmakers": ",".join(BOOKS)}, key)
        requests += 1
        found = parse_odds(odds if isinstance(odds, dict) else {})
        if not found:
            warnings.append(f"{away} at {home}: no player lines posted yet ({describe(odds) if isinstance(odds, dict) else 'bad answer'})")
            continue
        games_matched += 1
        names_seen = set()
        for (pn, mk, book, point), rec in found.items():
            names_seen.add(pn)
            p = ours.get(pn)
            if p is None:
                continue
            ent = out_players.setdefault((game_date, p["team"], p["name"]), {"n": p["name"], "t": p["team"], "d": game_date})
            ent.setdefault(mk, {"m": [], "a": []})
            ent[mk]["m" if rec["type"] == "main" else "a"].append([book, point, rec["o"], rec["u"]])
        keys_game = set(out_players) - before
        fresh_keys |= keys_game
        if len(keys_game) >= MIN_PLAYERS_TO_CACHE:
            new_cache[eid] = {"game_date": game_date, "commence": e["commence_time"], "fetched": stamp(now),
                              "markets": list(MARKET_KEYS),
                              "players": [out_players[k] for k in keys_game]}
        book_players += len(names_seen)
        matched_players += len([n for n in names_seen if n in ours])
        for n in names_seen:
            if n not in ours:
                unmatched.append(n)
    if upcoming and games_matched == 0:
        errors.append("no game had readable player lines (see warnings)")
    share = matched_players / book_players if book_players else 1.0
    if book_players and share < MIN_MATCH_SHARE:
        warnings.append(f"only {matched_players} of {book_players} book players matched our players ({share:.0%})")
    players = list(out_players.values())
    for p in players:
        for mk in MARKET_KEYS:
            if mk in p:
                p[mk]["m"].sort(key=lambda r: (r[0], r[1]))
                p[mk]["a"].sort(key=lambda r: (r[0], r[1]))
    DATA.mkdir(exist_ok=True)
    save_cache(new_cache)
    OUT.write_text(json.dumps({
        "fetched": stamp(now), "epoch": int(now.timestamp()), "books": BOOKS, "source": "PropLine",
        "games": games_matched, "players": players}, separators=(",", ":")), encoding="utf-8")
    health = {"run": stamp(now), "ok": not errors, "errors": errors, "warnings": warnings, "warning_count": len(warnings),
              "events_listed": len(events), "events_upcoming": len(upcoming), "games_with_lines": games_matched,
              "players_with_lines": len(players), "book_players_unmatched": len(set(unmatched)), "unmatched_examples": sorted(set(unmatched))[:15],
              "requests_this_run": requests, "games_reused_from_cache": games_cached, "requests_left_today": QUOTA["remaining"], "daily_limit": QUOTA["limit"]}
    health["history_rows_added"] = append_history(now, [out_players[k] for k in fresh_keys], proj_by_key, opp_by_game_team)
    health["markets_priced"] = {mk: sum(1 for p in players if p.get(mk, {}).get("m")) for mk in MARKET_KEYS}
    HEALTH.write_text(json.dumps(health, indent=2), encoding="utf-8")
    log(f"Lines for {len(players)} players in {games_matched} games ({requests} requests, {games_cached} games reused from cache; {QUOTA['remaining']} left today). Wrote {OUT}")
    for w in warnings:
        log(f"  WARNING: {w}")
    for er in errors:
        log(f"  ERROR: {er}")
    return health


DUNK_CREDITS = {"used": 0, "remaining": None}


def dunkapi_call(tool, body, key):
    url = f"{DUNKAPI_BASE}/{tool}"
    req = urllib.request.Request(
        url,
        data=json.dumps(body or {}).encode("utf-8"),
        headers={"x-api-key": key, "Content-Type": "application/json", "User-Agent": "nba-props/1.0", "Accept": "application/json"},
        method="POST",
    )
    last = None
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                used = r.headers.get("X-Credits-Used")
                rem = r.headers.get("X-Credits-Remaining")
                if used is not None and used.isdigit():
                    DUNK_CREDITS["used"] += int(used)
                if rem is not None and rem.isdigit():
                    DUNK_CREDITS["remaining"] = int(rem)
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", "replace")[:200]
            if e.code == 401:
                raise LinesError("the DunkAPI key was rejected (401). Check the DUNKAPI_API_KEY secret")
            if e.code == 429:
                raise LinesError(f"DunkAPI rate limit or credit limit reached (429): {msg}")
            if e.code >= 500 and attempt == 0:
                last = f"{e.code} {msg}"
                time.sleep(3)
                continue
            raise LinesError(f"DunkAPI returned {e.code} for {tool}: {msg}")
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last = str(e)
            if attempt == 0:
                time.sleep(3)
                continue
            raise LinesError(f"could not reach DunkAPI ({last})")
    raise LinesError(f"DunkAPI request failed: {last}")


def parse_dunkapi_props(props):
    """-> {(player_norm, 'pts'|'reb'|'ast'|'pra', book, point): {'o': price, 'u': price, 'type': 'main', 'name': display}}"""
    found = {}
    allowed_books = set(BOOKS)
    for row in props or []:
        if row.get("stale"):
            continue
        mk = MARKETS.get(row.get("market"))
        if not mk:
            continue
        book = str(row.get("bookmaker") or "").strip().lower()
        if book not in allowed_books:
            continue
        player = row.get("player_name")
        point, over, under = row.get("line"), row.get("over_odds"), row.get("under_odds")
        if not player or point is None or over is None or under is None:
            continue
        try:
            point = float(point)
            over = int(round(float(over)))
            under = int(round(float(under)))
        except (TypeError, ValueError):
            continue
        found[(norm(player), mk, book, point)] = {
            "o": over,
            "u": under,
            "type": "main",
            "name": re.sub(r"\s*\([^)]*\)\s*$", "", str(player)),
        }
    return found


def run_dunkapi(key, now=None, api_fn=None, refresh=False):
    """Fetch upcoming NBA player props (pts, reb, ast, pra) from DunkAPI in one call per game."""
    api_fn = api_fn or dunkapi_call
    DUNK_CREDITS["used"] = 0
    DUNK_CREDITS["remaining"] = None
    cache = {} if refresh else load_cache()
    new_cache, fresh_keys, games_cached = {}, set(), 0
    now = now or datetime.now(timezone.utc)
    errors, warnings = [], []
    proj_by_key = {}
    opp_by_game_team = {}
    if PROJECTIONS.exists():
        proj = json.loads(PROJECTIONS.read_text(encoding="utf-8"))
        ours_by_game = {}
        for p in proj["players"]:
            ours_by_game.setdefault((p["game_date"], p["team"] if p["home"] else p["opp"], p["opp"] if p["home"] else p["team"]), {})[norm(p["name"])] = p
            proj_by_key[(p["game_date"], p["team"], p["name"])] = p
            opp_by_game_team[(p["game_date"], p["team"])] = p["opp"]
    else:
        log(f"Note: {PROJECTIONS} not found; building roster lookup from {SCHEDULE_CSV} + {GAMES_CSV}")
        ours_by_game, opp_by_game_team = build_ours_from_csv()

    sched = api_fn("get_schedule", {"days": 2}, key)
    events = (sched.get("data") or {}).get("games") if isinstance(sched, dict) else []
    if not isinstance(events, list):
        raise LinesError(f"unexpected DunkAPI schedule answer: {str(sched)[:150]}")
    horizon = now + timedelta(hours=LOOKAHEAD_HOURS)
    upcoming = []
    for e in events:
        try:
            t = datetime.fromisoformat(str(e["starts_at"]).replace("Z", "+00:00"))
        except Exception:
            continue
        if now - timedelta(minutes=1) <= t <= horizon:
            upcoming.append((t, e))
    upcoming.sort(key=lambda x: x[0])
    upcoming = upcoming[:MAX_EVENTS]
    log(f"DunkAPI lists {len(events)} NBA games, {len(upcoming)} start in the next {LOOKAHEAD_HOURS} hours")

    out_players, unmatched, book_players, matched_players, games_matched, requests = {}, [], 0, 0, 0, 1
    for t, e in upcoming:
        home_info = e.get("home") or {}
        away_info = e.get("away") or {}
        home = TEAM_CODES.get(home_info.get("name")) or home_info.get("abbrev")
        away = TEAM_CODES.get(away_info.get("name")) or away_info.get("abbrev")
        if not home or not away:
            warnings.append(f"unknown team in DunkAPI game {e.get('game_id')}: {away_info} / {home_info}")
            continue
        d = et_date(e["starts_at"])
        ours = None
        for off in (0, -1, 1):
            gd = (d + timedelta(days=off)).strftime("%d/%m/%Y")
            if (gd, home, away) in ours_by_game:
                ours, game_date = ours_by_game[(gd, home, away)], gd
                break
        if ours is None:
            warnings.append(f"no projections for {away} at {home} on {d.strftime('%d/%m/%Y')} (lines skipped)")
            continue
        eid = f"dunk:{e['game_id']}"
        cached = cache.get(eid)
        if cached and cached.get("game_date") == game_date and cached.get("markets") == list(MARKET_KEYS) and cached.get("players"):
            for ent in cached["players"]:
                out_players[(ent["d"], ent["t"], ent["n"])] = ent
            games_matched += 1
            games_cached += 1
            new_cache[eid] = cached
            continue
        before = set(out_players)
        resp = api_fn("get_player_props", {"game_id": str(e["game_id"]), "limit": 2000}, key)
        requests += 1
        props = (resp.get("data") or {}).get("props") if isinstance(resp, dict) else []
        found = parse_dunkapi_props(props)
        if not found:
            warnings.append(f"{away} at {home}: no player lines posted yet on DunkAPI")
            continue
        games_matched += 1
        names_seen = set()
        for (pn, mk, book, point), rec in found.items():
            names_seen.add(pn)
            p = ours.get(pn)
            if p is None:
                continue
            ent = out_players.setdefault((game_date, p["team"], p["name"]), {"n": p["name"], "t": p["team"], "d": game_date})
            ent.setdefault(mk, {"m": [], "a": []})
            ent[mk]["m"].append([book, point, rec["o"], rec["u"]])
        keys_game = set(out_players) - before
        fresh_keys |= keys_game
        if len(keys_game) >= MIN_PLAYERS_TO_CACHE:
            new_cache[eid] = {"game_date": game_date, "commence": e["starts_at"], "fetched": stamp(now),
                              "markets": list(MARKET_KEYS),
                              "players": [out_players[k] for k in keys_game]}
        book_players += len(names_seen)
        matched_players += len([n for n in names_seen if n in ours])
        for n in names_seen:
            if n not in ours:
                unmatched.append(n)
    if upcoming and games_matched == 0:
        errors.append("no game had readable player lines on DunkAPI (see warnings)")
    share = matched_players / book_players if book_players else 1.0
    if book_players and share < MIN_MATCH_SHARE:
        warnings.append(f"only {matched_players} of {book_players} book players matched our players ({share:.0%})")
    players = list(out_players.values())
    for p in players:
        for mk in MARKET_KEYS:
            if mk in p:
                p[mk]["m"].sort(key=lambda r: (r[0], r[1]))
                p[mk]["a"].sort(key=lambda r: (r[0], r[1]))
    DATA.mkdir(exist_ok=True)
    save_cache(new_cache)
    OUT.write_text(json.dumps({
        "fetched": stamp(now), "epoch": int(now.timestamp()), "books": BOOKS, "source": "DunkAPI",
        "games": games_matched, "players": players}, separators=(",", ":")), encoding="utf-8")
    health = {"run": stamp(now), "source": "DunkAPI", "ok": not errors, "errors": errors, "warnings": warnings, "warning_count": len(warnings),
              "events_listed": len(events), "events_upcoming": len(upcoming), "games_with_lines": games_matched,
              "players_with_lines": len(players), "book_players_unmatched": len(set(unmatched)), "unmatched_examples": sorted(set(unmatched))[:15],
              "requests_this_run": requests, "games_reused_from_cache": games_cached,
              "credits_used_this_run": DUNK_CREDITS["used"], "credits_remaining": DUNK_CREDITS["remaining"]}
    health["history_rows_added"] = append_history(now, [out_players[k] for k in fresh_keys], proj_by_key, opp_by_game_team)
    health["markets_priced"] = {mk: sum(1 for p in players if p.get(mk, {}).get("m")) for mk in MARKET_KEYS}
    HEALTH.write_text(json.dumps(health, indent=2), encoding="utf-8")
    log(f"Lines (DunkAPI) for {len(players)} players in {games_matched} games ({requests} requests, {DUNK_CREDITS['used']} credits used, {DUNK_CREDITS['remaining']} remaining). Wrote {OUT}")
    for w in warnings:
        log(f"  WARNING: {w}")
    for er in errors:
        log(f"  ERROR: {er}")
    return health


def main():
    propline_key = os.environ.get("PROPLINE_API_KEY", "").strip()
    dunk_key = os.environ.get("DUNKAPI_API_KEY", "").strip()
    refresh = "--refresh" in sys.argv
    source = "auto"
    if "--source" in sys.argv:
        idx = sys.argv.index("--source")
        if idx + 1 < len(sys.argv):
            source = sys.argv[idx + 1].strip().lower()
    try:
        if source == "dunkapi":
            if not dunk_key:
                raise LinesError("DUNKAPI_API_KEY is not set.")
            health = run_dunkapi(dunk_key, refresh=refresh)
        elif source == "propline":
            if not propline_key:
                raise LinesError("PROPLINE_API_KEY is not set.")
            health = run(propline_key, refresh=refresh)
        else:
            # Prefer PropLine (1,000 req/day free) to conserve DunkAPI's monthly credit balance.
            if propline_key:
                try:
                    health = run(propline_key, refresh=refresh)
                except LinesError as e:
                    if not dunk_key:
                        raise
                    log(f"PropLine failed ({e}); falling back to DunkAPI")
                    health = run_dunkapi(dunk_key, refresh=refresh)
            elif dunk_key:
                health = run_dunkapi(dunk_key, refresh=refresh)
            else:
                raise LinesError("Neither PROPLINE_API_KEY nor DUNKAPI_API_KEY is set. Add a repository secret in Settings > Secrets and variables > Actions")
    except LinesError as e:
        DATA.mkdir(exist_ok=True)
        HEALTH.write_text(json.dumps({"run": stamp(datetime.now(timezone.utc)), "ok": False, "errors": [str(e)], "warnings": [], "warning_count": 0}, indent=2), encoding="utf-8")
        log(f"ERROR: {e}")
        return 1
    return 0 if health["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
