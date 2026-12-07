"""Interactive Streamlit dashboard for Cricsheet match-state research."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from plotly.subplots import make_subplots

from stats_validation import (
    PRESSURE_MIN_SITUATIONS,
    VENUE_MIN_MATCHES,
    adjust_pvalues,
    apply_player_threshold,
    compare_paired,
    compare_proportions,
    proportion_interval,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DELIVERIES_PATH = DATA_DIR / "deliveries.parquet"
MATCHES_PATH = DATA_DIR / "matches.parquet"
FORMATS = {"t20i": "T20", "odi": "ODI", "test": "Test"}
PALETTE = ["#55d6a6", "#ffb454", "#8c9eff", "#ff719a", "#52c7ea"]

st.set_page_config(
    page_title="Cricket Momentum & Pressure",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded",
)
px.defaults.template = "plotly_dark"
px.defaults.color_discrete_sequence = PALETTE
px.defaults.width = None


def _apply_style(light_mode: bool = False) -> None:
    st.markdown(
        """
        <style>
        :root {
            --cricket-ink: #e9f1f3;
            --cricket-muted: #9fb2bb;
            --cricket-accent: #55d6a6;
            --cricket-panel: rgba(18, 35, 44, .78);
            --cricket-border: rgba(135, 174, 181, .16);
        }
        .stApp {
            background:
                radial-gradient(ellipse at 86% 0%, rgba(32, 113, 92, .18), transparent 34rem),
                radial-gradient(ellipse at 8% 4%, rgba(49, 91, 126, .18), transparent 32rem),
                #0a1118;
            color: var(--cricket-ink);
        }
        [data-testid="stHeader"] { background: rgba(10, 17, 24, .65); }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #101c24 0%, #0c151c 100%);
            border-right: 1px solid var(--cricket-border);
        }
        [data-testid="stMain"] .block-container {
            max-width: 1500px;
            padding-top: 2rem;
            padding-bottom: 4rem;
        }
        [data-testid="stMetric"] {
            background: var(--cricket-panel);
            border: 1px solid var(--cricket-border);
            border-radius: 16px;
            padding: 18px 20px;
            box-shadow: 0 12px 30px rgba(0, 0, 0, .13);
            min-height: 116px;
        }
        [data-testid="stMetricLabel"] p {
            color: var(--cricket-muted);
            font-size: .79rem;
            letter-spacing: .075em;
            text-transform: uppercase;
        }
        [data-testid="stMetricValue"] {
            color: var(--cricket-ink);
            font-weight: 720;
        }
        [data-testid="stMetricDelta"] { font-size: .82rem; }
        [data-testid="stRadio"] > div[role="radiogroup"] {
            gap: .55rem;
            flex-wrap: wrap;
        }
        [data-testid="stRadio"] > div[role="radiogroup"] label {
            background: rgba(18, 35, 44, .72);
            border: 1px solid var(--cricket-border);
            border-radius: 999px;
            padding: .48rem .9rem;
            transition: border-color .15s ease, background .15s ease;
        }
        [data-testid="stRadio"] > div[role="radiogroup"] label:hover {
            border-color: rgba(85, 214, 166, .65);
            background: rgba(35, 76, 67, .48);
        }
        [data-testid="stRadio"] input[type="radio"] { accent-color: #55d6a6; }
        [data-testid="stSlider"] input[type="range"] { accent-color: #55d6a6; }
        [data-testid="stRadio"] > div[role="radiogroup"] label:has(input:checked) {
            border-color: rgba(85, 214, 166, .66);
            background: rgba(35, 76, 67, .55);
        }
        [data-testid="stRadio"] > div[role="radiogroup"] label p {
            font-size: .86rem;
            font-weight: 600;
        }
        [data-testid="stDataFrame"], [data-testid="stPlotlyChart"] {
            border-radius: 14px;
        }
        .cricket-hero {
            position: relative;
            overflow: hidden;
            padding: 1.8rem 2rem;
            margin: .25rem 0 1.25rem;
            border: 1px solid rgba(112, 201, 168, .23);
            border-radius: 22px;
            background: linear-gradient(115deg, rgba(22, 55, 52, .94), rgba(15, 31, 42, .94) 56%, rgba(30, 43, 62, .92));
            box-shadow: 0 18px 48px rgba(0, 0, 0, .2);
        }
        .cricket-hero:after {
            content: "";
            position: absolute;
            width: 18rem;
            height: 18rem;
            right: -5rem;
            top: -9rem;
            border-radius: 50%;
            border: 1px solid rgba(112, 201, 168, .20);
            box-shadow: 0 0 0 28px rgba(112, 201, 168, .035), 0 0 0 58px rgba(112, 201, 168, .025);
        }
        .cricket-eyebrow {
            color: #7ce0b7;
            font-size: .74rem;
            font-weight: 750;
            letter-spacing: .16em;
            text-transform: uppercase;
        }
        .cricket-title {
            margin: .55rem 0 .35rem;
            color: #f1f8f6;
            font-size: clamp(1.7rem, 3.2vw, 2.65rem);
            font-weight: 760;
            letter-spacing: -.045em;
            line-height: 1.13;
        }
        .cricket-subtitle {
            max-width: 60rem;
            color: #b6c8c8;
            font-size: .96rem;
        }
        .cricket-tag {
            display: inline-block;
            margin-top: .9rem;
            padding: .32rem .62rem;
            color: #b6f4d9;
            border: 1px solid rgba(124, 224, 183, .28);
            border-radius: 999px;
            background: rgba(20, 91, 68, .25);
            font-size: .74rem;
            font-weight: 650;
        }
        .section-kicker {
            margin: .35rem 0 .2rem;
            color: #70d7b0;
            font-size: .72rem;
            font-weight: 750;
            letter-spacing: .13em;
            text-transform: uppercase;
        }
        .section-title {
            margin: 0 0 .45rem;
            font-size: 1.5rem;
            font-weight: 720;
            letter-spacing: -.025em;
        }
        .section-note {
            margin-bottom: 1rem;
            color: var(--cricket-muted);
            font-size: .9rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    if light_mode:
        st.markdown(
            """
            <style>
            .stApp { background: #f1f5f6; color: #172a33; }
            [data-testid="stHeader"] { background: rgba(241,245,246,.9); }
            [data-testid="stSidebar"] {
                background: linear-gradient(180deg, #ffffff 0%, #eaf1f2 100%);
                border-right: 1px solid rgba(32,64,74,.15);
            }
            [data-testid="stMetric"] {
                background: rgba(255,255,255,.92);
                border-color: rgba(32,64,74,.15);
                box-shadow: 0 12px 30px rgba(20,50,60,.07);
            }
            [data-testid="stMetricValue"] { color: #172a33; }
            [data-testid="stMetricLabel"] p, .section-note { color: #607783; }
            [data-testid="stRadio"] > div[role="radiogroup"] label {
                color: #19333b;
                background: rgba(255,255,255,.9);
                border-color: rgba(32,64,74,.15);
            }
            </style>
            """,
            unsafe_allow_html=True,
        )


def _literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


@st.cache_resource(show_spinner="Opening the Parquet dataset…")
def _connection(deliveries_path: str, matches_path: str) -> duckdb.DuckDBPyConnection:
    connection = duckdb.connect(database=":memory:")
    connection.execute("SET threads = 4")
    connection.execute(
        "CREATE VIEW deliveries AS SELECT * FROM read_parquet("
        f"{_literal(deliveries_path.replace(chr(92), '/'))})"
    )
    connection.execute(
        "CREATE VIEW matches AS SELECT * FROM read_parquet("
        f"{_literal(matches_path.replace(chr(92), '/'))})"
    )
    return connection


def _query(sql: str, connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    cursor = connection.cursor()
    try:
        return cursor.execute(sql).fetchdf()
    finally:
        cursor.close()


def _format_filter(formats: list[str], alias: str) -> str:
    if not formats:
        return "FALSE"
    return f"{alias}.format IN ({', '.join(_literal(value) for value in formats)})"


def _sidebar_filters(connection: duckdb.DuckDBPyConnection) -> tuple[list[str], str]:
    st.sidebar.title("Match filters")
    format_rows = _query("SELECT DISTINCT format FROM matches ORDER BY format", connection)
    options = format_rows["format"].tolist()
    formats = st.sidebar.multiselect(
        "Format",
        options=options,
        default=options,
        format_func=lambda value: FORMATS.get(value, value.upper()),
    )
    tournament = st.sidebar.text_input("Tournament contains", placeholder="e.g. IPL or World Cup")
    year_bounds = _query(
        """
        SELECT MIN(TRY_CAST(substr(match_date, 1, 4) AS INTEGER)) AS first_year,
            MAX(TRY_CAST(substr(match_date, 1, 4) AS INTEGER)) AS last_year
        FROM matches
        """,
        connection,
    ).iloc[0]
    year_min = int(year_bounds["first_year"] or 2001)
    year_max = int(year_bounds["last_year"] or year_min)
    year_range = st.sidebar.slider(
        "Match year",
        min_value=year_min,
        max_value=year_max,
        value=(year_min, year_max),
        key="season_range",
    )
    venue_rows = _query(
        "SELECT DISTINCT venue_name FROM matches WHERE venue_name IS NOT NULL ORDER BY venue_name",
        connection,
    )
    st.sidebar.multiselect(
        "Venues",
        options=venue_rows["venue_name"].tolist(),
        default=[],
        help="Leave empty to include every venue.",
        key="selected_venues",
    )
    st.sidebar.slider(
        "Minimum pressure sample",
        min_value=5,
        max_value=100,
        value=PRESSURE_MIN_SITUATIONS,
        step=5,
        key="min_pressure_sample",
        help="Minimum batter situations shown in pressure comparisons.",
    )
    st.sidebar.toggle("Light mode", key="light_mode", value=False)
    return formats, tournament.strip()


def _filter_clause(
    formats: list[str],
    tournament: str,
    alias: str,
    table: str = "deliveries",
) -> str:
    conditions = [_format_filter(formats, alias)]
    if tournament:
        conditions.append(
            f"COALESCE({alias}.event_name, '') ILIKE {_literal('%' + tournament + '%')}"
        )
    year_range = st.session_state.get("season_range")
    if year_range:
        conditions.append(
            f"TRY_CAST(substr({alias}.match_date, 1, 4) AS INTEGER) "
            f"BETWEEN {int(year_range[0])} AND {int(year_range[1])}"
        )
    venues = st.session_state.get("selected_venues", [])
    if venues:
        conditions.append(
            f"{alias}.venue_name IN ({', '.join(_literal(value) for value in venues)})"
        )
    return " AND ".join(conditions)


def _title(question: str, subtitle: str | None = None) -> None:
    st.markdown(
        f'<div class="section-title">{question}</div>',
        unsafe_allow_html=True,
    )
    if subtitle:
        st.markdown(
            f'<div class="section-note">{subtitle}</div>',
            unsafe_allow_html=True,
        )


def _empty_message(frame: pd.DataFrame, message: str = "No rows meet these filters.") -> bool:
    if frame.empty:
        st.info(message)
        return True
    return False


def _draw_pressure_page(
    connection: duckdb.DuckDBPyConnection, formats: list[str], tournament: str
) -> None:
    min_situations = int(st.session_state.get("min_pressure_sample", PRESSURE_MIN_SITUATIONS))
    st.header("A · Innings momentum & pressure")
    where = _filter_clause(formats, tournament, "d")

    _title(
        "Dot-ball chain collapse trigger",
        "Compare a batter's dismissal probability on their next two legal balls against the format "
        "baseline. Select a batter and format; hover for each sample size.",
    )
    pressure = _query(
        f"""
        WITH eligible AS (
            SELECT d.*,
                LEAD(wicket_count, 1) OVER (
                    PARTITION BY match_id, innings_no, striker_id ORDER BY delivery_seq
                ) AS next_wicket_1,
                LEAD(wicket_count, 2) OVER (
                    PARTITION BY match_id, innings_no, striker_id ORDER BY delivery_seq
                ) AS next_wicket_2
            FROM deliveries d
            WHERE {where} AND d.is_legal AND d.striker_id IS NOT NULL
        )
        SELECT striker_name, format, LEAST(dot_ball_streak, 5) AS dot_bucket,
            COUNT(*) AS situations,
            SUM(CASE WHEN COALESCE(next_wicket_1, 0) + COALESCE(next_wicket_2, 0) > 0 THEN 1 ELSE 0 END) AS dismissals
        FROM eligible
        WHERE next_wicket_1 IS NOT NULL OR next_wicket_2 IS NOT NULL
        GROUP BY striker_name, format, dot_bucket
        """,
        connection,
    )
    if not _empty_message(pressure, "No two-ball follow-up states were found."):
        pressure["dismissal_rate"] = pressure["dismissals"] / pressure["situations"]
        selection = st.columns(2)
        with selection[0]:
            selected_format = st.selectbox(
                "Hazard comparison format",
                options=formats,
                format_func=lambda value: FORMATS.get(value, value.upper()),
                key="pressure_format",
            )
        format_pressure = pressure[pressure["format"] == selected_format]
        player_samples = (
            format_pressure.groupby("striker_name", as_index=False)["situations"]
            .sum()
            .query("situations >= @min_situations")
            .sort_values("situations", ascending=False)
        )
        with selection[1]:
            selected_player = st.selectbox(
                "Compare a batter",
                options=["Format average"] + player_samples["striker_name"].tolist(),
                key="pressure_player",
                help=f"Only batters with at least {min_situations} follow-up observations are listed.",
            )
        curve = (
            format_pressure.groupby("dot_bucket", as_index=False)
            .agg(situations=("situations", "sum"), dismissals=("dismissals", "sum"))
        )
        curve["dismissal_rate"] = curve["dismissals"] / curve["situations"]
        low_pressure = curve[curve["dot_bucket"] <= 2]
        high_pressure = curve[curve["dot_bucket"] >= 3]
        low_rate = (
            low_pressure["dismissals"].sum() / low_pressure["situations"].sum()
            if not low_pressure.empty
            else 0
        )
        high_rate = (
            high_pressure["dismissals"].sum() / high_pressure["situations"].sum()
            if not high_pressure.empty
            else 0
        )
        relative_rise = (high_rate / low_rate - 1) * 100 if low_rate else 0
        total_high_situations = int(high_pressure["situations"].sum())
        high_ci = (
            proportion_interval(int(high_pressure["dismissals"].sum()), total_high_situations)
            if total_high_situations
            else None
        )
        metric_cols = st.columns(2)
        metric_cols[0].metric(
            "Dismissal after 3+ dots",
            f"{high_rate:.1%}",
            delta=f"{relative_rise:+.1f}% vs. 0–2 dots",
            help=f"Next-two-ball dismissal probability across {total_high_situations:,} situations.",
        )
        metric_cols[1].metric(
            "Wilson 95% interval",
            f"{high_ci.lower:.1%}–{high_ci.upper:.1%}" if high_ci else "Not enough data",
        )

        dot_curve = go.Figure()
        dot_curve.add_trace(
            go.Scatter(
                x=curve["dot_bucket"],
                y=curve["dismissal_rate"] * 100,
                mode="lines+markers",
                name="Format baseline",
                line={"color": "#ff5b62", "width": 3},
                fill="tozeroy",
                fillcolor="rgba(255,91,98,.12)",
                customdata=curve[["situations", "dismissals"]],
                hovertemplate="%{x} dots<br>Baseline %{y:.1f}%<br>N=%{customdata[0]:,}"
                "<br>Dismissals=%{customdata[1]:,}<extra></extra>",
            )
        )
        if selected_player != "Format average":
            player_curve = format_pressure[
                format_pressure["striker_name"] == selected_player
            ].sort_values("dot_bucket")
            dot_curve.add_trace(
                go.Scatter(
                    x=player_curve["dot_bucket"],
                    y=player_curve["dismissal_rate"] * 100,
                    mode="lines+markers",
                    name=selected_player,
                    line={"color": "#55d6a6", "width": 3, "dash": "dash"},
                    customdata=player_curve[["situations", "dismissals"]],
                    hovertemplate="%{x} dots<br>Player %{y:.1f}%<br>N=%{customdata[0]:,}"
                    "<br>Dismissals=%{customdata[1]:,}<extra></extra>",
                )
            )
        dot_curve.update_layout(
            xaxis={
                "title": "Consecutive dot balls faced by striker",
                "tickmode": "array",
                "tickvals": list(range(6)),
                "ticktext": ["0 dots", "1 dot", "2 dots", "3 dots", "4 dots", "5+ dots"],
            },
            yaxis={"title": "Dismissal probability on next 2 balls (%)", "rangemode": "tozero"},
            hovermode="x unified",
            legend={"orientation": "h", "y": 1.12},
            margin={"t": 28, "b": 10},
            height=390,
        )
        st.plotly_chart(dot_curve, width="stretch")
        pressure_players = (
            format_pressure[format_pressure["dot_bucket"] >= 3]
            .groupby(["striker_name", "format"], as_index=False)
            .agg(situations=("situations", "sum"), dismissals=("dismissals", "sum"))
        )
        pressure_players = pressure_players[
            pressure_players["situations"] >= min_situations
        ].copy()
        if not pressure_players.empty:
            pressure_players["dismissal_rate"] = (
                pressure_players["dismissals"] / pressure_players["situations"]
            )
            intervals = pressure_players.apply(
                lambda row: proportion_interval(int(row.dismissals), int(row.situations)),
                axis=1,
            )
            pressure_players["ci_low"] = [interval.lower for interval in intervals]
            pressure_players["ci_high"] = [interval.upper for interval in intervals]
            pressure_players = pressure_players.sort_values(
                ["dismissal_rate", "situations"], ascending=[True, False]
            )
            st.markdown(
                f"**Most resistant batters** · at least {min_situations} pressure situations; "
                "Wilson 95% intervals are included."
            )
            st.dataframe(
                pressure_players[
                    ["striker_name", "format", "situations", "dismissal_rate", "ci_low", "ci_high"]
                ].head(20),
                hide_index=True,
                width="stretch",
            )
        else:
            st.info(
                f"No batter has reached the minimum of {min_situations} qualifying situations."
            )
        st.download_button(
            "Download pressure table (CSV)",
            pressure_players.to_csv(index=False).encode("utf-8"),
            file_name="dot_ball_pressure_batters.csv",
            mime="text/csv",
            key="download_pressure",
        )

    _title(
        "Post-wicket scoring recovery and wicket clusters",
        "Scoring is shown across the first 12 legal balls after a wicket. A 2+ wicket cluster "
        "means two dismissals in the preceding 12 legal deliveries of that innings.",
    )
    recovery = _query(
        f"""
        SELECT format, post_wicket_balls AS balls_after_wicket,
            AVG(total_runs) AS mean_runs_per_ball,
            COUNT(*) AS legal_deliveries
        FROM deliveries d
        WHERE {where} AND d.is_legal
          AND d.post_wicket_balls BETWEEN 1 AND 12
        GROUP BY format, balls_after_wicket
        ORDER BY format, balls_after_wicket
        """,
        connection,
    )
    if not _empty_message(recovery):
        baseline = _query(
            f"""
            SELECT format, AVG(total_runs) AS innings_baseline
            FROM deliveries d
            WHERE {where} AND d.is_legal
            GROUP BY format
            """,
            connection,
        )
        recovery = recovery.merge(baseline, on="format", how="left")
        st.plotly_chart(
            px.line(
                recovery,
                x="balls_after_wicket",
                y="mean_runs_per_ball",
                color="format",
                markers=True,
                hover_data=["legal_deliveries", "innings_baseline"],
                labels={"mean_runs_per_ball": "Runs per legal ball", "balls_after_wicket": "Legal balls since wicket"},
            ),
            width="stretch",
        )
        recovery_time: list[dict[str, Any]] = []
        for format_name, group in recovery.groupby("format"):
            base = float(group["innings_baseline"].iloc[0])
            recovered = group[group["mean_runs_per_ball"] >= base * 0.9]
            recovery_time.append(
                {
                    "format": FORMATS.get(format_name, format_name),
                    "first distance at/above 90% of baseline": (
                        int(recovered["balls_after_wicket"].min()) if not recovered.empty else None
                    ),
                    "baseline runs/ball": base,
                }
            )
        st.dataframe(pd.DataFrame(recovery_time), hide_index=True, width="stretch")
        recovered_balls = [
            row["first distance at/above 90% of baseline"]
            for row in recovery_time
            if row["first distance at/above 90% of baseline"] is not None
        ]
        if recovered_balls:
            st.metric(
                "Post-wicket recovery",
                f"{sum(recovered_balls) / len(recovered_balls):.1f} balls",
                help="Mean first point at which the observed run rate reaches 90% of the format baseline.",
            )

    clusters = _query(
        f"""
        WITH legal_events AS (
            SELECT d.*,
                SUM(wicket_count) OVER (
                    PARTITION BY match_id, innings_no
                    ORDER BY delivery_seq ROWS BETWEEN 11 PRECEDING AND CURRENT ROW
                ) AS wickets_in_last_12
            FROM deliveries d
            WHERE {where} AND d.is_legal
        ),
        innings AS (
            SELECT match_id, format, innings_no, batting_team,
                BOOL_OR(wickets_in_last_12 >= 2) AS has_cluster,
                BOOL_OR(batting_team_won) AS batting_team_won
            FROM legal_events
            GROUP BY match_id, format, innings_no, batting_team
        )
        SELECT format,
            CASE WHEN has_cluster THEN 'Cluster present' ELSE 'No cluster' END AS cluster_group,
            COUNT(*) AS innings,
            SUM(CASE WHEN batting_team_won THEN 1 ELSE 0 END) AS wins
        FROM innings
        WHERE batting_team_won IS NOT NULL
        GROUP BY format, cluster_group
        """,
        connection,
    )
    if not _empty_message(clusters, "No decided innings in this selection."):
        clusters["win_rate"] = clusters["wins"] / clusters["innings"]
        st.plotly_chart(
            px.bar(
                clusters,
                x="format",
                y="win_rate",
                color="cluster_group",
                barmode="group",
                hover_data=["innings"],
                labels={"win_rate": "Batting-side match win rate"},
            ),
            width="stretch",
        )
        cluster_rates = clusters.pivot_table(
            index="format", columns="cluster_group", values="win_rate", aggfunc="mean"
        )
        if "Cluster present" in cluster_rates.columns:
            cluster_losses = 1 - cluster_rates["Cluster present"].mean()
            comparison = (
                cluster_rates["No cluster"].mean()
                if "No cluster" in cluster_rates.columns
                else None
            )
            st.metric(
                "Batting loss rate with wicket cluster",
                f"{cluster_losses:.1%}",
                delta=(
                    f"{(1 - comparison) - cluster_losses:+.1%} vs. no cluster"
                    if comparison is not None
                    else None
                ),
                help="Descriptive innings-level share; a cluster is 2+ wickets in a rolling 12-ball window.",
            )

    _title(
        "Boundary drought vs. dismissal mode",
        "The source records dismissal kind but not catch location or shot intent. 'Caught' is only "
        "a caught-dismissal proxy, not proof of an aerial boundary catch or a forced shot.",
    )
    modes = _query(
        f"""
        SELECT format, striker_name,
            CASE WHEN boundary_drought >= 18 THEN '18+ ball drought'
                 ELSE 'Normal flow (<18 balls)' END AS batter_state,
            CASE
                WHEN lower(wicket_types) LIKE '%caught and bowled%' THEN 'Caught & bowled'
                WHEN lower(wicket_types) LIKE '%caught%' THEN 'Caught'
                WHEN lower(wicket_types) LIKE '%bowled%' OR lower(wicket_types) LIKE '%lbw%' THEN 'Bowled / LBW'
                WHEN lower(wicket_types) LIKE '%run out%' THEN 'Run out'
                WHEN lower(wicket_types) LIKE '%stumped%' THEN 'Stumped'
                WHEN wicket_count > 0 THEN 'Other dismissal'
            END AS dismissal_mode,
            SUM(wicket_count) AS dismissals
        FROM deliveries d
        WHERE {where} AND wicket_count > 0 AND striker_name IS NOT NULL
        GROUP BY format, striker_name, batter_state, dismissal_mode
        """,
        connection,
    )
    if not _empty_message(modes, "No dismissal records were found for the selected filters."):
        drought_players = (
            modes[modes["batter_state"] == "18+ ball drought"]
            .groupby("striker_name")["dismissals"]
            .sum()
        )
        drought_players = drought_players[drought_players >= 5].sort_values(ascending=False)
        player_choices = ["All batters"] + drought_players.index.tolist()
        selected_drought_player = st.selectbox(
            "Boundary-drought batter",
            options=player_choices,
            key="drought_player",
            help="Player choices require at least five dismissals after a boundary drought.",
        )
        mode_view = modes.copy()
        if selected_drought_player != "All batters":
            mode_view = mode_view[mode_view["striker_name"] == selected_drought_player]
        mode_view = (
            mode_view.groupby(["format", "batter_state", "dismissal_mode"], as_index=False)
            .agg(dismissals=("dismissals", "sum"))
        )
        mode_view["cohort_total"] = mode_view.groupby(
            ["format", "batter_state"]
        )["dismissals"].transform("sum")
        mode_view["share_pct"] = mode_view["dismissals"] / mode_view["cohort_total"] * 100
        st.plotly_chart(
            px.bar(
                mode_view,
                x="dismissal_mode",
                y="share_pct",
                color="format",
                facet_col="batter_state",
                barmode="group",
                hover_data=["dismissals", "cohort_total"],
                labels={
                    "share_pct": "Share of recorded dismissals (%)",
                    "dismissal_mode": "Recorded dismissal type",
                    "batter_state": "Batter boundary state",
                    "format": "Format",
                },
            ),
            width="stretch",
        )
        shares = mode_view.groupby(["batter_state", "dismissal_mode"])["dismissals"].sum()
        totals = mode_view.groupby("batter_state")["dismissals"].sum()
        drought_caught = shares.get(("18+ ball drought", "Caught"), 0) / max(
            totals.get("18+ ball drought", 0), 1
        )
        normal_caught = shares.get(("Normal flow (<18 balls)", "Caught"), 0) / max(
            totals.get("Normal flow (<18 balls)", 0), 1
        )
        st.metric(
            "Recorded caught-dismissal share after drought",
            f"{drought_caught:.1%}",
            delta=f"{(drought_caught - normal_caught):+.1%} vs. normal flow",
            help="Cricsheet identifies dismissal kind, not whether the catch followed an aerial boundary attempt.",
        )

    _title(
        "Innings worm and Manhattan turning points",
        "Average cumulative runs and per-over runs are compared by whether the batting side won. "
        "The over index follows the actual innings, including shortened innings.",
    )
    worm = _query(
        f"""
        WITH over_runs AS (
            SELECT match_id, format, innings_no, batting_team_won, over_number,
                SUM(total_runs) AS runs,
                SUM(wicket_count) AS wickets
            FROM deliveries d
            WHERE {where} AND over_number <= 50
            GROUP BY match_id, format, innings_no, batting_team_won, over_number
        ),
        trajectories AS (
            SELECT *,
                SUM(runs) OVER (
                    PARTITION BY match_id, innings_no ORDER BY over_number
                ) AS cumulative_runs
            FROM over_runs
        )
        SELECT format, innings_no,
            CASE WHEN batting_team_won THEN 'Batting side won' ELSE 'Batting side lost / no result' END AS outcome,
            over_number,
            AVG(cumulative_runs) AS mean_cumulative_runs,
            AVG(runs) AS mean_over_runs,
            AVG(wickets) AS mean_wickets
        FROM trajectories
        GROUP BY format, innings_no, outcome, over_number
        ORDER BY format, innings_no, over_number
        """,
        connection,
    )
    if not _empty_message(worm):
        left, right = st.columns(2)
        with left:
            st.plotly_chart(
                px.line(
                    worm,
                    x="over_number",
                    y="mean_cumulative_runs",
                    color="outcome",
                    line_dash="innings_no",
                    facet_col="format",
                    labels={"over_number": "Over", "mean_cumulative_runs": "Mean cumulative runs"},
                ),
                width="stretch",
            )
        with right:
            st.plotly_chart(
                px.bar(
                    worm,
                    x="over_number",
                    y="mean_over_runs",
                    color="outcome",
                    facet_col="format",
                    barmode="group",
                    labels={"over_number": "Over", "mean_over_runs": "Mean runs per over"},
                ),
                width="stretch",
            )

    _draw_featured_match(connection, formats, tournament)


def _draw_featured_match(
    connection: duckdb.DuckDBPyConnection, formats: list[str], tournament: str
) -> None:
    _title(
        "Ball-by-ball match explorer",
        "Choose a recent match to inspect cumulative runs, over-by-over scoring and wicket events. "
        "The archive does not include player shot coordinates or wagon-wheel locations.",
    )
    match_filter = _filter_clause(formats, tournament, "m", "matches")
    match_options = _query(
        f"""
        SELECT match_id, format, match_date, team_a, team_b, event_name, venue_name
        FROM matches m
        WHERE {match_filter}
        ORDER BY match_date DESC NULLS LAST, match_id DESC
        LIMIT 300
        """,
        connection,
    )
    if _empty_message(match_options, "No featured matches match the active filters."):
        return
    match_options["label"] = match_options.apply(
        lambda row: (
            f"{row['match_date'] or 'Date unknown'} · {row['team_a'] or '?'} vs "
            f"{row['team_b'] or '?'} · {FORMATS.get(row['format'], row['format'])} · "
            f"{row['event_name'] or row['venue_name'] or 'International match'}"
        ),
        axis=1,
    )
    selected_label = st.selectbox(
        "Featured match",
        options=match_options["label"].tolist(),
        key="featured_match",
    )
    selected_id = match_options.loc[
        match_options["label"] == selected_label, "match_id"
    ].iloc[0]
    match_row = match_options[match_options["match_id"] == selected_id].iloc[0]
    over_totals = _query(
        f"""
        SELECT innings_no, batting_team, over_number,
            SUM(total_runs) AS over_runs, SUM(wicket_count) AS wickets
        FROM deliveries
        WHERE match_id = {_literal(str(selected_id))}
        GROUP BY innings_no, batting_team, over_number
        ORDER BY innings_no, over_number
        """,
        connection,
    )
    if _empty_message(over_totals, "Ball-by-ball data was unavailable for this match."):
        return
    over_totals["cumulative_runs"] = over_totals.groupby("innings_no")["over_runs"].cumsum()
    figure = make_subplots(specs=[[{"secondary_y": True}]])
    for innings_no, frame in over_totals.groupby("innings_no", sort=True):
        team = str(frame["batting_team"].iloc[0])
        figure.add_trace(
            go.Bar(
                x=frame["over_number"],
                y=frame["over_runs"],
                name=f"Innings {innings_no} · runs/over",
                opacity=0.36,
                legendgroup=f"innings-{innings_no}",
                offsetgroup=str(innings_no),
                hovertemplate=(
                    f"{team}<br>Over %{{x}}<br>Over runs %{{y}}"
                    "<extra></extra>"
                ),
            ),
            secondary_y=True,
        )
        figure.add_trace(
            go.Scatter(
                x=frame["over_number"],
                y=frame["cumulative_runs"],
                mode="lines+markers",
                name=f"{team} · cumulative",
                line={"width": 3},
                legendgroup=f"innings-{innings_no}",
                customdata=frame[["over_runs", "wickets"]],
                hovertemplate=(
                    f"{team}<br>Over %{{x}}<br>Cumulative %{{y}}"
                    "<br>Over runs %{customdata[0]}"
                    "<br>Wickets %{customdata[1]}<extra></extra>"
                ),
            ),
            secondary_y=False,
        )
        wicket_rows = frame[frame["wickets"] > 0]
        if not wicket_rows.empty:
            figure.add_trace(
                go.Scatter(
                    x=wicket_rows["over_number"],
                    y=wicket_rows["cumulative_runs"],
                    mode="markers",
                    name=f"{team} · wickets",
                    marker={"symbol": "x", "size": 11, "color": "#ff5b62"},
                    showlegend=False,
                    hovertemplate=f"{team}<br>Over %{{x}}<br>Wicket event<extra></extra>",
                ),
                secondary_y=False,
            )
    figure.update_layout(
        title=f"{match_row['team_a']} vs {match_row['team_b']} · {match_row['venue_name'] or 'venue unknown'}",
        barmode="group",
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.14},
        margin={"t": 70, "b": 10},
        height=470,
    )
    figure.update_xaxes(title_text="Over")
    figure.update_yaxes(title_text="Cumulative runs", secondary_y=False, rangemode="tozero")
    figure.update_yaxes(title_text="Runs in over", secondary_y=True, rangemode="tozero")
    st.plotly_chart(figure, width="stretch")
    st.download_button(
        "Download selected match by-over data (CSV)",
        over_totals.to_csv(index=False).encode("utf-8"),
        file_name=f"{str(selected_id).replace(':', '_')}_over_data.csv",
        mime="text/csv",
        key="download_featured_match",
    )


def _draw_strategy_page(
    connection: duckdb.DuckDBPyConnection, formats: list[str], tournament: str
) -> None:
    st.header("B · Phase specialization, matchups & strategy")
    where = _filter_clause(formats, tournament, "d")
    _title(
        "Phase-by-phase specialization",
        "Batters need at least 120 T20, 300 ODI, or 600 Test legal balls; bowlers need 20, 30, "
        "or 50 overs respectively. Values are compared with the format/phase baseline.",
    )
    phase = _query(
        f"""
        WITH player AS (
            SELECT format, match_phase, striker_id, striker_name,
                SUM(batter_runs) AS batter_runs,
                COUNT(*) FILTER (WHERE is_legal) AS balls_faced,
                100.0 * SUM(batter_runs) / NULLIF(COUNT(*) FILTER (WHERE is_legal), 0) AS strike_rate
            FROM deliveries d
            WHERE {where} AND striker_id IS NOT NULL
            GROUP BY format, match_phase, striker_id, striker_name
        ),
        baseline AS (
            SELECT format, match_phase,
                100.0 * SUM(batter_runs) / NULLIF(COUNT(*) FILTER (WHERE is_legal), 0) AS baseline_sr
            FROM deliveries d
            WHERE {where}
            GROUP BY format, match_phase
        )
        SELECT p.*, b.baseline_sr, p.strike_rate - b.baseline_sr AS vs_baseline
        FROM player p JOIN baseline b USING (format, match_phase)
        """,
        connection,
    )
    phase = apply_player_threshold(phase, "format", "balls_faced", "batter")
    if not _empty_message(phase, "No batter meets the sample-size threshold."):
        phase["rank_in_phase"] = phase.groupby(["format", "match_phase"])[
            "vs_baseline"
        ].rank(method="first", ascending=False)
        batter_phase = phase[phase["rank_in_phase"] <= 10]
        st.plotly_chart(
            px.scatter(
                batter_phase,
                x="baseline_sr",
                y="strike_rate",
                color="match_phase",
                size="balls_faced",
                hover_name="striker_name",
                facet_col="format",
                labels={"baseline_sr": "Format/phase baseline SR", "strike_rate": "Batter strike rate"},
            ),
            width="stretch",
        )
        st.dataframe(
            phase.sort_values("vs_baseline", ascending=False)[
                ["format", "match_phase", "striker_name", "balls_faced", "strike_rate", "baseline_sr", "vs_baseline"]
            ].head(40),
            hide_index=True,
            width="stretch",
        )

    bowlers = _query(
        f"""
        WITH player AS (
            SELECT format, match_phase, bowler_id, bowler_name,
                COUNT(*) FILTER (WHERE is_legal) AS legal_balls,
                SUM(wicket_count) AS wickets,
                SUM(total_runs - extras_byes - extras_legbyes - extras_penalty) AS runs_conceded,
                6.0 * SUM(total_runs - extras_byes - extras_legbyes - extras_penalty)
                    / NULLIF(COUNT(*) FILTER (WHERE is_legal), 0) AS economy
            FROM deliveries d
            WHERE {where} AND bowler_id IS NOT NULL
            GROUP BY format, match_phase, bowler_id, bowler_name
        ),
        baseline AS (
            SELECT format, match_phase,
                6.0 * SUM(total_runs - extras_byes - extras_legbyes - extras_penalty)
                    / NULLIF(COUNT(*) FILTER (WHERE is_legal), 0) AS baseline_economy
            FROM deliveries d
            WHERE {where}
            GROUP BY format, match_phase
        )
        SELECT p.*, b.baseline_economy, p.economy - b.baseline_economy AS economy_vs_baseline
        FROM player p JOIN baseline b USING (format, match_phase)
        """,
        connection,
    )
    bowlers["overs_bowled"] = bowlers["legal_balls"] / 6.0
    bowlers = apply_player_threshold(bowlers, "format", "overs_bowled", "bowler")
    if not _empty_message(bowlers, "No bowler meets the sample-size threshold."):
        st.markdown("**Bowlers with the lowest economy in each phase**")
        st.dataframe(
            bowlers.sort_values("economy")[
                [
                    "format",
                    "match_phase",
                    "bowler_name",
                    "overs_bowled",
                    "wickets",
                    "economy",
                    "baseline_economy",
                    "economy_vs_baseline",
                ]
            ].head(40),
            hide_index=True,
            width="stretch",
        )

    _title("Left-hand / right-hand matchup splits")
    known_hands = _query(
        f"""
        SELECT COUNT(*) AS known, COUNT(DISTINCT striker_id) AS players
        FROM deliveries d
        WHERE {where} AND striker_hand IN ('LHB', 'RHB')
        """,
        connection,
    )
    if known_hands.empty or int(known_hands.iloc[0]["known"]) == 0:
        st.warning(
            "The supplied Cricsheet archives and people.csv do not contain batting handedness. "
            "Add a verified player_handedness.csv (identifier,batting_hand; LHB/RHB) beside the "
            "archives and rerun the pipeline to enable this comparison. No handedness is inferred."
        )
    else:
        matchup = _query(
            f"""
            SELECT format, bowler_name, striker_hand,
                COUNT(*) FILTER (WHERE is_legal) AS legal_balls,
                SUM(total_runs - extras_byes - extras_legbyes - extras_penalty) AS runs_conceded,
                SUM(wicket_count) AS wickets,
                6.0 * SUM(total_runs - extras_byes - extras_legbyes - extras_penalty)
                    / NULLIF(COUNT(*) FILTER (WHERE is_legal), 0) AS economy,
                6.0 * COUNT(*) FILTER (WHERE is_legal)
                    / NULLIF(SUM(wicket_count), 0) AS balls_per_wicket
            FROM deliveries d
            WHERE {where} AND striker_hand IN ('LHB', 'RHB')
            GROUP BY format, bowler_name, striker_hand
            """,
            connection,
        )
        matchup = apply_player_threshold(matchup, "format", "legal_balls", "batter")
        if not _empty_message(matchup):
            st.plotly_chart(
                px.scatter(
                    matchup,
                    x="economy",
                    y="balls_per_wicket",
                    color="striker_hand",
                    size="legal_balls",
                    hover_name="bowler_name",
                    labels={"balls_per_wicket": "Balls per wicket"},
                ),
                width="stretch",
            )
            st.dataframe(matchup, hide_index=True, width="stretch")

    _title(
        "Anchor vs. aggressor balance in 50+ run partnerships",
        "Partnerships are segmented by innings wicket count. Batter strike-rate categories use "
        "a transparent heuristic: both ≥120 is dual aggression; one <100 and one ≥120 is anchor + power hitter.",
    )
    partnerships = _query(
        f"""
        WITH partnership_totals AS (
            SELECT match_id, format, innings_no, partnership_id, partnership_key,
                MAX(batting_team_won::INT) AS won,
                SUM(total_runs) AS partnership_runs
            FROM deliveries d
            WHERE {where}
            GROUP BY match_id, format, innings_no, partnership_id, partnership_key
        ),
        player_rates AS (
            SELECT match_id, format, innings_no, partnership_id, partnership_key,
                COALESCE(striker_id, striker_name) AS batter_key,
                100.0 * SUM(batter_runs) / NULLIF(COUNT(*) FILTER (WHERE is_legal), 0) AS strike_rate
            FROM deliveries d
            WHERE {where}
            GROUP BY match_id, format, innings_no, partnership_id, partnership_key,
                COALESCE(striker_id, striker_name)
        ),
        partnership_rates AS (
            SELECT match_id, format, innings_no, partnership_id, partnership_key,
                COUNT(DISTINCT batter_key) AS batters,
                MAX(strike_rate) AS faster_sr,
                MIN(strike_rate) AS slower_sr
            FROM player_rates
            GROUP BY match_id, format, innings_no, partnership_id, partnership_key
        ),
        partnership AS (
            SELECT t.*, r.batters, r.faster_sr, r.slower_sr
            FROM partnership_totals t
            JOIN partnership_rates r USING (match_id, format, innings_no, partnership_id, partnership_key)
            WHERE t.partnership_runs >= 50 AND r.batters >= 2
        )
        SELECT format, partnership_runs, won,
            CASE
                WHEN slower_sr >= 120 THEN 'Dual aggression'
                WHEN slower_sr < 100 AND faster_sr >= 120 THEN 'Anchor + power hitter'
                ELSE 'Balanced / other'
            END AS partnership_style
        FROM partnership
        """,
        connection,
    )
    if not _empty_message(partnerships):
        partnership_summary = (
            partnerships.groupby(["format", "partnership_style"], as_index=False)
            .agg(partnerships=("won", "size"), wins=("won", "sum"))
        )
        partnership_summary["win_probability"] = (
            partnership_summary["wins"] / partnership_summary["partnerships"]
        )
        st.plotly_chart(
            px.bar(
                partnership_summary,
                x="partnership_style",
                y="win_probability",
                color="format",
                barmode="group",
                hover_data=["partnerships"],
                labels={"win_probability": "Batting-side match win probability"},
            ),
            width="stretch",
        )

    _title(
        "Death-over survival profiles",
        "Containment is measured by dot-ball share; wicket impact and wide/no-ball costs are shown separately.",
    )
    death = _query(
        f"""
        SELECT format, bowler_name,
            COUNT(*) FILTER (WHERE is_legal) / 6.0 AS overs,
            SUM(total_runs - extras_byes - extras_legbyes - extras_penalty) AS runs_conceded,
            SUM(wicket_count) AS wickets,
            COUNT(*) FILTER (WHERE is_dot_ball) AS dots,
            SUM(extras_wides + extras_noballs) AS illegal_extra_runs,
            100.0 * COUNT(*) FILTER (WHERE is_dot_ball)
                / NULLIF(COUNT(*) FILTER (WHERE is_legal), 0) AS dot_pct,
            6.0 * SUM(total_runs - extras_byes - extras_legbyes - extras_penalty)
                / NULLIF(COUNT(*) FILTER (WHERE is_legal), 0) AS economy
        FROM deliveries d
        WHERE {where} AND match_phase = 'Death'
        GROUP BY format, bowler_name
        """,
        connection,
    )
    death = apply_player_threshold(death, "format", "overs", "bowler")
    if not _empty_message(death, "No death bowler meets the minimum-overs threshold."):
        st.plotly_chart(
            px.scatter(
                death,
                x="dot_pct",
                y="wickets",
                color="format",
                size="overs",
                hover_name="bowler_name",
                labels={"dot_pct": "Dot-ball containment (%)"},
            ),
            width="stretch",
        )
        st.dataframe(
            death.sort_values("economy")[
                ["format", "bowler_name", "overs", "economy", "dot_pct", "wickets", "illegal_extra_runs"]
            ].head(40),
            hide_index=True,
            width="stretch",
        )


def _draw_conditions_page(
    connection: duckdb.DuckDBPyConnection, formats: list[str], tournament: str
) -> None:
    st.header("C · Venue conditions, toss bias & era evolution")
    where_match = _filter_clause(formats, tournament, "m", "matches")
    where_delivery = _filter_clause(formats, tournament, "d")
    _title(
        "Toss, venue & chasing advantage",
        f"Venue-level comparisons require at least {VENUE_MIN_MATCHES} matches per toss decision. "
        "The test is a two-proportion z-test; non-significant venues are retained for context.",
    )
    toss = _query(
        f"""
        SELECT venue_name,
            COUNT(*) FILTER (WHERE toss_decision = 'field') AS field_matches,
            SUM(CASE WHEN toss_decision = 'field' AND winner = toss_winner THEN 1 ELSE 0 END) AS field_wins,
            COUNT(*) FILTER (WHERE toss_decision = 'bat') AS bat_matches,
            SUM(CASE WHEN toss_decision = 'bat' AND winner = toss_winner THEN 1 ELSE 0 END) AS bat_wins
        FROM matches m
        WHERE {where_match}
        GROUP BY venue_name
        HAVING COUNT(*) FILTER (WHERE toss_decision = 'field') >= {VENUE_MIN_MATCHES}
           AND COUNT(*) FILTER (WHERE toss_decision = 'bat') >= {VENUE_MIN_MATCHES}
        """,
        connection,
    )
    if not _empty_message(toss, "No venue has sufficient matches for both toss decisions."):
        toss["field_win_rate"] = toss["field_wins"] / toss["field_matches"]
        toss["bat_win_rate"] = toss["bat_wins"] / toss["bat_matches"]
        toss["difference"] = toss["field_win_rate"] - toss["bat_win_rate"]
        toss["p_value"] = toss.apply(
            lambda row: compare_proportions(
                (int(row.field_wins), int(row.bat_wins)),
                (int(row.field_matches), int(row.bat_matches)),
            ),
            axis=1,
        )
        toss["q_value_fdr"] = adjust_pvalues(toss["p_value"])
        toss["statistically_meaningful_95pct"] = toss["q_value_fdr"] < 0.05
        st.plotly_chart(
            px.scatter(
                toss,
                x="bat_win_rate",
                y="field_win_rate",
                color="statistically_meaningful_95pct",
                size="field_matches",
                hover_name="venue_name",
                hover_data=["difference", "p_value", "q_value_fdr"],
                labels={"bat_win_rate": "Toss winner win rate after choosing bat", "field_win_rate": "After choosing field"},
            ),
            width="stretch",
        )
        st.dataframe(toss.sort_values("q_value_fdr"), hide_index=True, width="stretch")

    _title(
        "Second-innings acceleration: venue proxy for dew",
        "No supplied field identifies night matches, dew, or start times. This compares overs 11–20 "
        "of second innings with first innings at the same venues; it is a venue/innings proxy, not a dew effect.",
    )
    dew = _query(
        f"""
        SELECT venue_name, innings_no,
            SUM(total_runs - extras_byes - extras_legbyes - extras_penalty) * 6.0
                / NULLIF(COUNT(*) FILTER (WHERE is_legal), 0) AS economy,
            COUNT(*) FILTER (WHERE is_legal) / 6.0 AS overs
        FROM deliveries d
        WHERE {where_delivery} AND format = 't20i'
          AND innings_no IN (1, 2) AND over_number BETWEEN 11 AND 20
        GROUP BY venue_name, innings_no
        HAVING COUNT(*) FILTER (WHERE is_legal) >= 120
        """,
        connection,
    )
    if not _empty_message(dew, "Insufficient second-innings overs in the selected T20 data."):
        pivot = dew.pivot_table(index="venue_name", columns="innings_no", values="economy").dropna()
        if pivot.empty:
            st.info("No venue has enough overs in both innings for this comparison.")
        else:
            pivot = pivot.rename(columns={1: "First innings", 2: "Second innings"})
            pivot["difference"] = pivot["Second innings"] - pivot["First innings"]
            if len(pivot) >= 2:
                p_value = compare_paired(pivot["First innings"], pivot["Second innings"])
                st.caption(
                    f"Paired venue comparison, Wilcoxon signed-rank p={p_value:.4g}; "
                    "this tests innings differences only and cannot identify dew causality."
                )
            else:
                st.info("At least two venues with both innings are required for a paired test.")
            st.plotly_chart(
                px.bar(
                    pivot.sort_values("difference").reset_index(),
                    x="venue_name",
                    y="difference",
                    labels={"difference": "Second-innings economy minus first-innings economy"},
                ),
                width="stretch",
            )

    _title(
        "Evolution of first-innings par scores",
        "T20 first-innings totals and powerplay runs are grouped by year and Cricsheet team type.",
    )
    trends = _query(
        f"""
        WITH innings AS (
            SELECT match_id, format, team_type, TRY_CAST(substr(match_date, 1, 4) AS INTEGER) AS year,
                SUM(total_runs) AS first_innings_runs,
                SUM(total_runs) FILTER (WHERE over_number <= 6) AS powerplay_runs
            FROM deliveries d
            WHERE {where_delivery} AND format = 't20i' AND innings_no = 1
            GROUP BY match_id, format, team_type, year
        )
        SELECT team_type, year, AVG(first_innings_runs) AS mean_par_score,
            AVG(powerplay_runs) AS mean_powerplay_runs, COUNT(*) AS matches
        FROM innings
        WHERE year IS NOT NULL
        GROUP BY team_type, year
        ORDER BY year
        """,
        connection,
    )
    if not _empty_message(trends, "No T20 year/type observations found."):
        observed_types = {str(value).casefold() for value in trends["team_type"].dropna().unique()}
        if observed_types and not any(
            marker in value for value in observed_types for marker in ("franchise", "domestic", "club")
        ):
            st.info(
                "The supplied T20 archive contains international matches only; PSL/IPL franchise "
                "records are not present, so this selection cannot compare franchise eras."
            )
        left, right = st.columns(2)
        with left:
            st.plotly_chart(
                px.line(
                    trends,
                    x="year",
                    y="mean_par_score",
                    color="team_type",
                    markers=True,
                    hover_data=["matches"],
                    labels={"mean_par_score": "Mean first-innings total"},
                ),
                width="stretch",
            )
        with right:
            st.plotly_chart(
                px.line(
                    trends,
                    x="year",
                    y="mean_powerplay_runs",
                    color="team_type",
                    markers=True,
                    hover_data=["matches"],
                    labels={"mean_powerplay_runs": "Mean powerplay runs"},
                ),
                width="stretch",
            )

    _title(
        "Home-ground familiarity vs. neutral venues",
        "The supplied files do not label home teams. 'Repeat venue' means a team has at least "
        "three archived matches at that venue; it is not asserted to be the team's home ground.",
    )
    familiarity = _query(
        f"""
        WITH team_venues AS (
            SELECT team_a AS team, venue_name, COUNT(DISTINCT match_id) AS matches_at_venue
            FROM matches
            GROUP BY team_a, venue_name
            UNION ALL
            SELECT team_b AS team, venue_name, COUNT(DISTINCT match_id) AS matches_at_venue
            FROM matches
            GROUP BY team_b, venue_name
        )
        SELECT CASE WHEN tv.matches_at_venue >= 3 THEN 'Repeat venue (3+ matches)'
                    ELSE 'Limited / neutral venue' END AS venue_experience,
            COUNT(DISTINCT d.match_id) AS matches,
            SUM(d.total_runs) * 6.0 / NULLIF(COUNT(*) FILTER (WHERE d.is_legal), 0) AS batting_run_rate,
            COUNT(DISTINCT d.match_id) FILTER (WHERE d.batting_team_won) * 1.0
                / NULLIF(COUNT(DISTINCT d.match_id), 0) AS batting_win_share
        FROM deliveries d
        JOIN team_venues tv ON tv.team = d.batting_team AND tv.venue_name = d.venue_name
        WHERE {where_delivery}
        GROUP BY venue_experience
        """,
        connection,
    )
    if not _empty_message(familiarity):
        st.plotly_chart(
            px.bar(
                familiarity,
                x="venue_experience",
                y="batting_win_share",
                color="venue_experience",
                hover_data=["matches", "batting_run_rate"],
                labels={"batting_win_share": "Batting-side win share"},
            ),
            width="stretch",
        )


def _draw_clutch_page(
    connection: duckdb.DuckDBPyConnection, formats: list[str], tournament: str
) -> None:
    st.header("D · Clutch scenarios & discipline cost")
    where = _filter_clause(formats, tournament, "d")
    _title(
        "High-required-rate escape artists",
        "Chase states require RRR >12 at the start of the final five overs (25–30 legal balls remain). "
        "Player batting position is derived from first appearance as striker, not an official scorecard position.",
    )
    clutch = _query(
        f"""
        WITH pressure AS (
            SELECT *,
                LEAST(
                    scheduled_overs * balls_per_over
                    - (legal_balls_after - CASE WHEN is_legal THEN 1 ELSE 0 END),
                    scheduled_overs * balls_per_over
                ) AS balls_remaining_before
            FROM deliveries d
            WHERE {where} AND innings_target IS NOT NULL AND scheduled_overs = 20
        )
        SELECT striker_name, batting_position,
            COUNT(DISTINCT match_id) AS attempts,
            COUNT(DISTINCT match_id) FILTER (WHERE batting_team_won) AS wins
        FROM pressure
        WHERE required_run_rate > 12 AND balls_remaining_before BETWEEN 25 AND 30
        GROUP BY striker_name, batting_position
        HAVING COUNT(DISTINCT match_id) >= {PRESSURE_MIN_SITUATIONS}
        """,
        connection,
    )
    if not _empty_message(
        clutch,
        f"No batter has {PRESSURE_MIN_SITUATIONS} qualifying chase matches in this selection.",
    ):
        clutch["win_rate"] = clutch["wins"] / clutch["attempts"]
        intervals = clutch.apply(
            lambda row: proportion_interval(int(row.wins), int(row.attempts)),
            axis=1,
        )
        clutch["ci_low"] = [interval.lower for interval in intervals]
        clutch["ci_high"] = [interval.upper for interval in intervals]
        st.plotly_chart(
            px.scatter(
                clutch,
                x="attempts",
                y="win_rate",
                color="batting_position",
                size="attempts",
                hover_name="striker_name",
                hover_data=["ci_low", "ci_high"],
                labels={"win_rate": "Match conversion rate", "attempts": "Distinct qualifying matches"},
            ),
            width="stretch",
        )
        st.dataframe(
            clutch.sort_values("win_rate", ascending=False),
            hide_index=True,
            width="stretch",
        )

    _title(
        "Extras and discipline in close finishes",
        "Close run wins are margins under 10 runs. Final-over finishes are inferred when the target "
        "is reached with no more than one over left; the delivered extras are compared with the run margin where available.",
    )
    discipline = _query(
        f"""
        WITH finish AS (
            SELECT match_id,
                BOOL_OR(
                    innings_target IS NOT NULL
                    AND runs_required_before > 0
                    AND total_runs >= runs_required_before
                    AND legal_balls_remaining_after <= balls_per_over
                ) AS final_over_finish
            FROM deliveries d
            WHERE {where}
            GROUP BY match_id
        ),
        extras AS (
            SELECT d.match_id,
                SUM(extras_wides + extras_noballs + extras_penalty) AS discipline_runs,
                SUM(extras_wides) AS wides,
                SUM(extras_noballs) AS no_balls,
                SUM(extras_penalty) AS penalty_runs
            FROM deliveries d
            WHERE {where}
            GROUP BY d.match_id
        )
        SELECT m.match_id, m.format, m.venue_name, m.margin_runs,
            COALESCE(e.discipline_runs, 0) AS discipline_runs,
            COALESCE(e.wides, 0) AS wides,
            COALESCE(e.no_balls, 0) AS no_balls,
            COALESCE(e.penalty_runs, 0) AS penalty_runs,
            f.final_over_finish,
            (m.margin_runs IS NOT NULL AND m.margin_runs < 10) AS close_run_finish,
            (m.margin_runs IS NOT NULL AND m.margin_runs < 10
                AND COALESCE(e.discipline_runs, 0) > m.margin_runs) AS extras_exceed_margin
        FROM matches m
        JOIN extras e USING (match_id)
        JOIN finish f USING (match_id)
        WHERE {_filter_clause(formats, tournament, "m", "matches")}
          AND (m.margin_runs BETWEEN 1 AND 9 OR f.final_over_finish)
        """,
        connection,
    )
    if not _empty_message(discipline, "No close run or inferred final-over finishes found."):
        summary = (
            discipline.groupby("format", as_index=False)
            .agg(
                matches=("match_id", "nunique"),
                extras_exceeding_margin=("extras_exceed_margin", "sum"),
                mean_wides=("wides", "mean"),
                mean_no_balls=("no_balls", "mean"),
            )
        )
        summary["share_extras_exceed_margin"] = (
            summary["extras_exceeding_margin"] / summary["matches"]
        )
        st.plotly_chart(
            px.bar(
                summary,
                x="format",
                y="share_extras_exceed_margin",
                hover_data=["matches", "mean_wides", "mean_no_balls"],
                labels={"share_extras_exceed_margin": "Share of all selected finishes where extras exceed run margin"},
            ),
            width="stretch",
        )
        st.dataframe(
            discipline.sort_values("discipline_runs", ascending=False),
            hide_index=True,
            width="stretch",
        )


def main() -> None:
    if not DELIVERIES_PATH.is_file() or not MATCHES_PATH.is_file():
        st.error("Parquet data is not ready. Run `python etl_parser.py` followed by `python feature_eng.py`.")
        st.stop()

    connection = _connection(str(DELIVERIES_PATH), str(MATCHES_PATH))
    formats, tournament = _sidebar_filters(connection)
    _apply_style(bool(st.session_state.get("light_mode", False)))
    px.defaults.template = (
        "plotly_white" if st.session_state.get("light_mode", False) else "plotly_dark"
    )
    pio.templates.default = px.defaults.template
    st.sidebar.caption(
        "Every chart uses the selected filters. Choose a research area below; sample thresholds "
        "and source limitations are explained on each page."
    )
    page_options = [
        "Overview",
        "A · Momentum & pressure",
        "B · Phases & matchups",
        "C · Venues & eras",
        "D · Clutch & discipline",
    ]
    page = st.radio(
        "Research area",
        page_options,
        horizontal=True,
        label_visibility="collapsed",
        key="research_area",
    )
    year_range = st.session_state.get("season_range")
    selected_venues = st.session_state.get("selected_venues", [])
    scope_formats = " + ".join(FORMATS.get(value, value.upper()) for value in formats)
    scope_venue = f"{len(selected_venues)} venue(s)" if selected_venues else "All venues"
    scope_years = (
        f"{year_range[0]}–{year_range[1]}" if year_range else "All years"
    )
    scope_label = f"{scope_formats} · {scope_years} · {scope_venue}"
    st.markdown(
        f"""
        <div class="cricket-hero">
          <div class="cricket-eyebrow">Cricsheet · Ball-by-ball intelligence</div>
          <div class="cricket-title">Read the match beyond the scorecard.</div>
          <div class="cricket-subtitle">
            Explore pressure, phase performance, venue patterns and clutch decisions across
            international T20s, ODIs and Tests.
          </div>
          <span class="cricket-tag">{scope_label} · LIVE DATA EXPLORER</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    export_matches = _query(
        f"""
        SELECT match_date, format, season, event_name, team_a, team_b, venue_name,
            toss_winner, toss_decision, winner, result_type, margin_runs, margin_wickets
        FROM matches m
        WHERE {_filter_clause(formats, tournament, "m", "matches")}
        ORDER BY match_date DESC NULLS LAST
        """,
        connection,
    )
    st.download_button(
        "Export filtered match metadata (CSV)",
        export_matches.to_csv(index=False).encode("utf-8"),
        file_name="filtered_cricket_match_metadata.csv",
        mime="text/csv",
        key="download_match_metadata",
    )
    st.markdown(
        '<div class="section-kicker">Research workspace</div>',
        unsafe_allow_html=True,
    )
    if not formats:
        st.warning("Select at least one format in the sidebar.")
        st.stop()

    where = _filter_clause(formats, tournament, "d")
    overview_totals = _query(
        f"""
        SELECT COUNT(DISTINCT match_id) AS matches,
            COUNT(*) AS deliveries,
            COUNT(DISTINCT striker_id) AS batters,
            COUNT(DISTINCT venue_name) AS venues,
            SUM(total_runs) * 6.0 / NULLIF(COUNT(*) FILTER (WHERE is_legal), 0) AS run_rate
        FROM deliveries d
        WHERE {where}
        """,
        connection,
    )
    if not overview_totals.empty and int(overview_totals.iloc[0]["matches"] or 0) > 0:
        total = overview_totals.iloc[0]
        kpis = st.columns(5)
        kpis[0].metric("Matches", f"{int(total['matches']):,}", help="Distinct matches in the current selection.")
        kpis[1].metric(
            "Deliveries",
            f"{int(total['deliveries']) / 1_000_000:.2f}M",
            help=f"{int(total['deliveries']):,} recorded deliveries in the current selection.",
        )
        kpis[2].metric("Batters", f"{int(total['batters']):,}", help="Players with a registered identifier.")
        kpis[3].metric("Venues", f"{int(total['venues']):,}")
        kpis[4].metric("Scoring rate", f"{float(total['run_rate']):.2f}", help="Runs per six legal deliveries.")

    if page == "Overview":
        st.markdown(
            '<div class="section-title">The shape of the game</div>'
            '<div class="section-note">A live snapshot of the selected formats and competitions. '
            'Filter by format or tournament in the sidebar; click and hover the charts to inspect detail.</div>',
            unsafe_allow_html=True,
        )
        innings = _query(
            f"""
            SELECT format, innings_no, AVG(runs) AS avg_runs,
                AVG(wickets) AS avg_wickets, COUNT(*) AS innings
            FROM (
                SELECT match_id, format, innings_no, batting_team,
                    SUM(total_runs) AS runs, SUM(wicket_count) AS wickets
                FROM deliveries d
                WHERE {where}
                GROUP BY match_id, format, innings_no, batting_team
            )
            GROUP BY format, innings_no
            ORDER BY format, innings_no
            """,
            connection,
        )
        phase = _query(
            f"""
            SELECT format, match_phase,
                SUM(total_runs) * 6.0 / NULLIF(COUNT(*) FILTER (WHERE is_legal), 0) AS run_rate,
                SUM(wicket_count) AS wickets
            FROM deliveries d
            WHERE {where}
            GROUP BY format, match_phase
            """,
            connection,
        )
        tournaments = _query(
            f"""
            SELECT COALESCE(event_name, 'Unspecified event') AS event_name,
                COUNT(DISTINCT match_id) AS matches,
                SUM(total_runs) * 6.0 / NULLIF(COUNT(*) FILTER (WHERE is_legal), 0) AS run_rate,
                SUM(wicket_count) AS wickets
            FROM deliveries d
            WHERE {where}
            GROUP BY event_name
            ORDER BY matches DESC
            LIMIT 10
            """,
            connection,
        )
        left, right = st.columns([1.25, 1])
        with left:
            _title("Scoring by innings", "Average innings total and wickets lost; hover for sample sizes.")
            if not _empty_message(innings):
                innings["format_label"] = innings["format"].map(FORMATS)
                st.plotly_chart(
                    px.bar(
                        innings,
                        x="innings_no",
                        y="avg_runs",
                        color="format_label",
                        barmode="group",
                        custom_data=["innings", "avg_wickets"],
                        labels={
                            "innings_no": "Innings",
                            "avg_runs": "Average total",
                            "format_label": "Format",
                        },
                        title="How much does an innings typically score?",
                    ).update_traces(
                        hovertemplate="Innings %{x}<br>Average runs %{y:.1f}"
                        "<br>Innings played %{customdata[0]:,}"
                        "<br>Average wickets %{customdata[1]:.1f}<extra></extra>"
                    ),
                    width="stretch",
                )
        with right:
            _title("Run rate through match phases", "Format-specific phase bands from the proposal.")
            if not _empty_message(phase):
                phase["format_label"] = phase["format"].map(FORMATS)
                st.plotly_chart(
                    px.bar(
                        phase,
                        x="match_phase",
                        y="run_rate",
                        color="format_label",
                        barmode="group",
                        hover_data=["wickets"],
                        category_orders={
                            "match_phase": ["Powerplay", "Middle", "Death"]
                        },
                        labels={
                            "match_phase": "Match phase",
                            "run_rate": "Runs per 6 legal balls",
                            "format_label": "Format",
                        },
                        title="Where does scoring accelerate?",
                    ),
                    width="stretch",
                )
        _title("Competition & event leaderboard", "Top events by archived match count in this selection.")
        if not _empty_message(tournaments):
            st.plotly_chart(
                px.bar(
                    tournaments.sort_values("matches"),
                    x="matches",
                    y="event_name",
                    orientation="h",
                    color="run_rate",
                    hover_data=["wickets"],
                    color_continuous_scale=["#193c44", "#55d6a6", "#ffb454"],
                    labels={
                        "matches": "Matches",
                        "event_name": "Competition / event",
                        "run_rate": "Run rate",
                    },
                ),
                width="stretch",
            )
        with st.expander("How to read this dashboard"):
            st.markdown(
                """
                - Filters apply across every research page. Use **Tournament contains** for a
                  competition or tour name; clear it to restore all events.
                - Player leaderboards use format-specific sample thresholds, and venue toss
                  comparisons adjust p-values for multiple testing.
                - The supplied files are international-only for T20; domestic franchise seasons
                  are not in the archive.
                - Missing batting-hand, dew/night, catch-location and official home-ground labels
                  are not guessed. Relevant pages distinguish proxies from directly measured fields.
                """
            )
    elif page.startswith("A"):
        _draw_pressure_page(connection, formats, tournament)
    elif page.startswith("B"):
        _draw_strategy_page(connection, formats, tournament)
    elif page.startswith("C"):
        _draw_conditions_page(connection, formats, tournament)
    else:
        _draw_clutch_page(connection, formats, tournament)


if __name__ == "__main__":
    main()
