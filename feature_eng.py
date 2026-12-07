"""Add match-state, pressure, and batting/bowling phase features."""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb


def _sql_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/").replace("'", "''")


def engineer_features(
    output_dir: Path,
    source_path: Path | None = None,
) -> int:
    source = source_path or output_dir / "deliveries_raw.parquet"
    matches = output_dir / "matches.parquet"
    destination = output_dir / "deliveries.parquet"
    temporary = output_dir / "deliveries_features.tmp.parquet"
    if not source.is_file():
        raise FileNotFoundError(f"Raw delivery Parquet file not found: {source}")
    if not matches.is_file():
        raise FileNotFoundError(f"Match Parquet file not found: {matches}")
    if temporary.exists():
        temporary.unlink()

    raw = _sql_path(source)
    matches_sql = _sql_path(matches)
    output = _sql_path(temporary)
    query = f"""
    COPY (
        WITH base AS (
            SELECT d.*,
                (d.winner = d.batting_team) AS batting_team_won,
                (d.winner = d.bowling_team) AS bowling_team_won
            FROM read_parquet('{raw}') AS d
        ),
        run_state AS (
            SELECT *,
                SUM(total_runs) OVER (
                    PARTITION BY match_id, innings_no
                    ORDER BY delivery_seq ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                ) AS innings_runs_after,
                SUM(CASE WHEN is_legal THEN 1 ELSE 0 END) OVER (
                    PARTITION BY match_id, innings_no
                    ORDER BY delivery_seq ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                ) AS legal_balls_after,
                SUM(CASE WHEN is_legal AND is_dot_ball THEN 1 ELSE 0 END) OVER (
                    PARTITION BY match_id, innings_no, COALESCE(striker_id, striker_name)
                    ORDER BY delivery_seq ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                ) AS dot_ball_streak,
                SUM(CASE WHEN is_legal AND NOT is_dot_ball THEN 1 ELSE 0 END) OVER (
                    PARTITION BY match_id, innings_no, COALESCE(striker_id, striker_name)
                    ORDER BY delivery_seq ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                ) AS dot_segment,
                SUM(CASE WHEN is_legal THEN 1 ELSE 0 END) OVER (
                    PARTITION BY match_id, innings_no, COALESCE(striker_id, striker_name)
                    ORDER BY delivery_seq ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                ) AS batter_legal_balls
            FROM base
        ),
        batter_state AS (
            SELECT *,
                MAX(CASE WHEN is_legal AND is_boundary THEN batter_legal_balls END) OVER (
                    PARTITION BY match_id, innings_no, COALESCE(striker_id, striker_name)
                    ORDER BY delivery_seq ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                ) AS previous_boundary_ball,
                SUM(CASE WHEN wicket_count > 0 THEN wicket_count ELSE 0 END) OVER (
                    PARTITION BY match_id, innings_no
                    ORDER BY delivery_seq ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                ) AS wickets_before,
                MAX(CASE WHEN wicket_count > 0 THEN legal_balls_after END) OVER (
                    PARTITION BY match_id, innings_no
                    ORDER BY delivery_seq ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                ) AS last_wicket_legal_ball
            FROM run_state
        ),
        position_state AS (
            SELECT *,
                DENSE_RANK() OVER (
                    PARTITION BY match_id, innings_no
                    ORDER BY first_seen_seq
                ) AS derived_batting_position
            FROM (
                SELECT *,
                    MIN(delivery_seq) OVER (
                        PARTITION BY match_id, innings_no, COALESCE(striker_id, striker_name)
                    ) AS first_seen_seq
                FROM batter_state
            )
        ),
        final AS (
            SELECT *,
                CASE
                    WHEN format = 't20i' AND over_number <= 6 THEN 'Powerplay'
                    WHEN format = 't20i' AND over_number <= 15 THEN 'Middle'
                    WHEN format = 't20i' THEN 'Death'
                    WHEN format = 'odi' AND over_number <= 10 THEN 'Powerplay'
                    WHEN format = 'odi' AND over_number <= 40 THEN 'Middle'
                    WHEN format = 'odi' THEN 'Death'
                    WHEN format = 'test' AND over_number <= 10 THEN 'Powerplay'
                    WHEN format = 'test' AND over_number <= 60 THEN 'Middle'
                    ELSE 'Death'
                END AS match_phase,
                SUM(CASE WHEN is_legal AND is_dot_ball THEN 1 ELSE 0 END) OVER (
                    PARTITION BY match_id, innings_no, COALESCE(striker_id, striker_name), dot_segment
                    ORDER BY delivery_seq ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                ) AS dot_ball_streak_feature,
                CASE
                    WHEN is_legal AND is_boundary THEN 0
                    ELSE batter_legal_balls - COALESCE(previous_boundary_ball, 0)
                END AS boundary_drought,
                CASE
                    WHEN wickets_before > 0 THEN legal_balls_after - last_wicket_legal_ball
                    ELSE NULL
                END AS post_wicket_balls,
                COALESCE(wickets_before, 0) AS partnership_id,
                CASE
                    WHEN COALESCE(striker_id, striker_name) <= COALESCE(non_striker_id, non_striker_name)
                    THEN COALESCE(striker_id, striker_name) || '|' || COALESCE(non_striker_id, non_striker_name)
                    ELSE COALESCE(non_striker_id, non_striker_name) || '|' || COALESCE(striker_id, striker_name)
                END AS partnership_key,
                CASE
                    WHEN wickets_before > 0
                     AND legal_balls_after - last_wicket_legal_ball BETWEEN 1 AND 12
                    THEN TRUE ELSE FALSE
                END AS post_wicket_window,
                (COALESCE(scheduled_overs, 0) * balls_per_over - legal_balls_after)
                    AS legal_balls_remaining_after,
                CASE
                    WHEN innings_target IS NOT NULL
                     AND scheduled_overs IS NOT NULL
                     AND scheduled_overs * balls_per_over - (legal_balls_after - CASE WHEN is_legal THEN 1 ELSE 0 END) > 0
                    THEN GREATEST(
                        innings_target - (innings_runs_after - total_runs),
                        0
                    ) * balls_per_over
                    / CAST(
                        scheduled_overs * balls_per_over
                        - (legal_balls_after - CASE WHEN is_legal THEN 1 ELSE 0 END)
                        AS DOUBLE
                    )
                    ELSE NULL
                END AS required_run_rate,
                innings_target - (innings_runs_after - total_runs) AS runs_required_before
            FROM position_state
        )
        SELECT
            match_id, format, season, match_date, event_name, team_type,
            venue_id, venue_name, city, toss_winner, toss_decision, winner,
            batting_team_won, bowling_team_won, scheduled_overs, balls_per_over,
            innings_no, innings_team, batting_team, bowling_team, innings_target,
            over_number, ball_in_over, delivery_seq, striker_id, striker_name,
            striker_unique_name, striker_hand, non_striker_id, non_striker_name,
            bowler_id, bowler_name, batter_runs, extras_total, total_runs,
            extras_wides, extras_noballs, extras_byes, extras_legbyes, extras_penalty,
            wicket_count, wicket_types, dismissed_players, is_legal, is_dot_ball,
            is_boundary, batting_position,
            match_phase,
            dot_ball_streak_feature AS dot_ball_streak,
            boundary_drought,
            post_wicket_balls,
            post_wicket_window,
            partnership_id,
            partnership_key,
            legal_balls_remaining_after,
            required_run_rate,
            runs_required_before,
            innings_runs_after,
            legal_balls_after,
            COALESCE(batting_position, derived_batting_position) AS derived_batting_position
        FROM final
    ) TO '{output}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)
    """
    with duckdb.connect() as connection:
        connection.execute("SET threads = 4")
        connection.execute(query)
        row_count = connection.execute(
            f"SELECT COUNT(*) FROM read_parquet('{output}')"
        ).fetchone()[0]
        raw_count = connection.execute(
            f"SELECT COUNT(*) FROM read_parquet('{raw}')"
        ).fetchone()[0]
        if row_count != raw_count:
            raise RuntimeError(
                f"Feature engineering changed the delivery count: {raw_count} -> {row_count}."
            )
        feature_check = connection.execute(
            f"""
            SELECT COUNT(*) FROM read_parquet('{output}')
            WHERE match_phase IS NULL OR dot_ball_streak IS NULL OR boundary_drought IS NULL
            """
        ).fetchone()[0]
        if feature_check:
            raise RuntimeError(f"{feature_check} delivery rows have missing required features.")

    temporary.replace(destination)
    if source.resolve() == (output_dir / "deliveries_raw.parquet").resolve():
        source.unlink()
    return row_count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    args = parser.parse_args()
    count = engineer_features(args.output_dir.resolve())
    print(f"Engineered {count:,} delivery rows into {args.output_dir.resolve() / 'deliveries.parquet'}")


if __name__ == "__main__":
    main()
