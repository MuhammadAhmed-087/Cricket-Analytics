# Cricket Momentum & Pressure Visualizer

A reproducible ETL and interactive Streamlit dashboard built from the three supplied
Cricsheet male JSON archives and the accompanying `people.csv` and `venues.csv` registers.

## Setup and run

From this directory, create/activate a virtual environment and install `requirements.txt`.
Then run:

```powershell
python etl_parser.py --verbose
python feature_eng.py
streamlit run app.py
```

## Source data

The pipeline expects these Cricsheet files beside the Python modules:
`t20s_male_json.zip`, `odis_male_json.zip`, `tests_male_json.zip`, `people.csv`, and
`venues.csv`. Obtain the current archives and registers from [Cricsheet Downloads](https://cricsheet.org/downloads/).
Source archives/registers and generated Parquet files are intentionally excluded from Git;
download the source files locally before running the ETL.

The ETL streams match JSON into `data\matches.parquet` and a temporary
`data\deliveries_raw.parquet`. Feature engineering writes the final
`data\deliveries.parquet` and removes the raw staging file after the row-count checks pass.
Use `--input-dir` / `--output-dir` with `etl_parser.py` if the source files are elsewhere.

## Tables and engineered fields

- `matches.parquet`: one row per match with format, teams, toss, result, date, venue-register
  join, and innings totals.
- `deliveries.parquet`: one row per recorded delivery with match and player-register joins,
  run extras, dismissal details, batting position, and phase/pressure features.
- `match_phase`: T20 (overs 1–6 / 7–15 / 16+), ODI (1–10 / 11–40 / 41+), and Test
  (1–10 / 11–60 / 61+) phase bands.
- `dot_ball_streak`: consecutive legal dot balls faced by the current batter; resets after
  their non-dot legal delivery.
- `boundary_drought`: legal balls faced since the current batter's previous boundary.
- `post_wicket_balls` / `post_wicket_window`: legal deliveries since the previous dismissal
  and whether the row falls within the first 12 of them.
- `required_run_rate`: chase rate at the start of the recorded delivery when a target and
  scheduled overs are available; limited-overs second innings and fourth Test innings targets
  are supported.
- Batter handedness is attached only from an optional, verified `player_handedness.csv` file.
  It must have `identifier,batting_hand` columns with `LHB` or `RHB` values. Handedness is not
  present in the supplied registers, so the app does not guess it.

## Dashboard research coverage

The Overview and pages A–D cover the proposal's pressure/momentum, phase/matchup, venue/toss/era,
and clutch/discipline questions. Player comparisons apply format-specific minimum ball/over
thresholds in `stats_validation.py`; confidence intervals and venue/toss tests use
Statsmodels/SciPy. Toss venue p-values are Benjamini–Hochberg adjusted across venues; the
second-innings proxy uses a paired Wilcoxon test on venues with both innings observed.

The Streamlit app includes filterable match years, formats, events and venues, an adjustable
pressure sample threshold, batter-vs-format dismissal-hazard comparison, a selectable featured
match over explorer, and CSV downloads for filtered match metadata, pressure rankings, and the
selected match's over-level data. A light-mode toggle is available in the sidebar.

Some source concepts are not explicit Cricsheet fields: catch location and shot intent, dew/night
conditions, and team home-ground status. The dashboard labels the available dismissal and venue
comparisons as proxies and does not claim that they establish those missing facts. The familiar
venue measure is a team's archive count at a ground, not an official home designation.
The supplied T20 archive contains international matches only; franchise league records needed
for direct PSL/IPL comparisons were not included in the provided files.
