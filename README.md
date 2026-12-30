# NBA Props

NBA Props is an automated, PTS-only NBA player-prop research pipeline. It:

- collects NBA schedules, box scores, injuries, and official NBA injury reports;
- fetches DraftKings and FanDuel player-points lines through PropLine;
- combines the closing market probability with recent usage, missing teammates, and blowout risk;
- produces daily Over/Under picks and logs them for grading;
- publishes a current dashboard at [`docs/index.html`](docs/index.html); and
- runs backtests and updates the data in GitHub Actions.

This repository currently focuses on **player points (`PTS`)**. It is not a general multi-market prop or parlay system.

## Live dashboard

The GitHub Pages site displays:

- today's PTS picks, sorted by model win probability;
- model probability, market probability, and estimated EV;
- filters for Over, Under, and all picks;
- each player's last five games; and
- this season's head-to-head results against the opponent.

The dashboard reads `docs/data.json`, generated from `data/pts_picks_latest.json` by `scripts/pts_model.py --predict`.

## How it works

### 1. Update NBA data

`scripts/update_data.py --mode daily` gets the schedule, recent box scores, and ESPN injury snapshots. It stores the results under `data/`, including `player_games.csv`, `schedule.csv`, and `injuries_latest.csv`.

Historical data can be backfilled with:

```bash
python scripts/update_data.py --mode backfill --start YYYY-MM-DD --end YYYY-MM-DD
```

### 2. Add official injury statuses

`scripts/injury_report.py --mode fetch` downloads official NBA injury-report PDFs, normalizes player names and statuses, tracks status changes, and writes the latest report and calibrated play probabilities.

It supports backfills and recalibration:

```bash
python scripts/injury_report.py --mode backfill --start dd/mm/yyyy --end dd/mm/yyyy
python scripts/injury_report.py --mode calibrate
```

### 3. Fetch PTS lines

`scripts/lines.py` asks PropLine for upcoming NBA player-points lines from DraftKings and FanDuel. It caches games with enough players, keeps a line history, and writes:

- `data/lines_latest.json`
- `data/lines_history.csv`
- `data/lines_health.json`
- `data/lines_cache.json`

A cached run uses existing results where possible. Use `--refresh` to ignore the cache and fetch every game again.

### 4. Build and evaluate the model

`scripts/pts_model.py --backtest` performs a strict chronological walk-forward backtest. Features are built only from information available before each game, preventing same-day and future information from leaking into a prediction.

The live model anchors to the de-vigged closing-market probability and adds four residual features:

| Feature | Meaning |
|---|---|
| `f_usg_l5_l20` | Recent 5-game usage relative to the 20-game baseline |
| `f_missing_pts` | Points per game removed by teammates listed Out or Doubtful |
| `f_blowout_star` | Blowout-margin mismatch adjusted for the player's recent starting rate |
| `f_miss_x_starter` | Missing teammate PPG interacted with recent starting rate (books under-adjust bench/role players more than starters) |

The backtest compares the live model with a coin flip, the closing market, the previous model, and several alternative feature sets. It writes `data/pts_backtest.json` with out-of-sample log-loss, Brier score, ROI, and closing-line value.

### 5. Produce and grade picks

`scripts/pts_model.py --predict` fits the live model on all available historical PTS rows, scores the latest sportsbook lines, filters candidates by positive EV, and writes:

- `data/pts_picks_latest.json`
- `data/pts_picks_log.csv`
- `docs/data.json`

`scripts/pts_model.py --grade` joins frozen picks with final box scores and closing lines. It updates `data/pts_grade.json` with wins, losses, pushes, pending picks, units, ROI, and closing-line value.

## Data files

The `data/` directory is the repository's persisted state:

| File | Purpose |
|---|---|
| `player_games.csv` | Historical ESPN player-box-score data |
| `schedule.csv` | Upcoming and historical game schedule |
| `injuries_latest.csv` | Latest ESPN injury snapshot |
| `injuries_official_history.csv` | Official NBA injury-status history |
| `play_probs.json` | Calibrated probability of playing by injury status |
| `lines_history.csv` | Time-stamped DraftKings/FanDuel PTS lines |
| `lines_latest.json` | Latest PTS lines used for prediction |
| `pts_backtest.json` | Walk-forward backtest report |
| `pts_picks_latest.json` | Current PTS picks |
| `pts_picks_log.csv` | Frozen pick history |
| `pts_grade.json` | Pick grading and CLV report |

Generated health files such as `health.json`, `lines_health.json`, and `injury_report_health.json` report source and processing status.

## Automation

Three GitHub Actions workflows keep the repository current:

- `daily.yml` refreshes data, lines, predictions, and grades twice per day.
- `pregame.yml` performs three higher-frequency PTS refreshes during the GMT+8 morning window.
- `smoke-test.yml` checks external data sources once per day.

The daily and pregame workflows commit updated `data/` and `docs/` files to the repository, so GitHub Pages can serve the latest dashboard.

## Local setup

Python 3.12 is used by the workflows. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

To update and predict lines locally:

```bash
export PROPLINE_API_KEY="your-free-propline-api-key"
python scripts/update_data.py --mode daily
python scripts/injury_report.py --mode fetch
python scripts/lines.py
python scripts/pts_model.py --predict
python scripts/pts_model.py --grade
```

For a full historical walk-forward report:

```bash
python scripts/pts_model.py --backtest
```

No key is required for ESPN data or official NBA injury-report data. PropLine requires a repository secret named `PROPLINE_API_KEY` for `lines.py` in GitHub Actions.

## Repository layout

```text
data/                    persisted source data and model outputs
docs/                    static GitHub Pages dashboard
scripts/
  update_data.py         ESPN schedule, box-score, and injury ingestion
  injury_report.py       NBA official injury-report ingestion and calibration
  lines.py               PropLine/DraftKings/FanDuel PTS line ingestion
  pts_model.py           PTS backtest, live prediction, and grading
  grade_lines.py         standalone line grading utilities
  smoke_test.py          external-source smoke checks
tests/test_core.py       synthetic probability and utility tests
.github/workflows/       scheduled refresh, pregame refresh, and smoke testing
```

## Important note

This project is for research and education. Model probabilities and EV estimates are not guarantees, and historical or backtest results do not establish future profitability. No one should interpret the dashboard as financial advice or place bets based on it without independently verifying current lines and injury information.
