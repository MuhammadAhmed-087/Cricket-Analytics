"""Convert Cricsheet JSON archives into compact Parquet tables."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import zipfile
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

LOGGER = logging.getLogger("cricket_etl")
ARCHIVES = {
    "t20i": "t20s_male_json.zip",
    "odi": "odis_male_json.zip",
    "test": "tests_male_json.zip",
}

MATCH_SCHEMA = pa.schema(
    [
        ("match_id", pa.string()),
        ("format", pa.string()),
        ("match_type", pa.string()),
        ("gender", pa.string()),
        ("season", pa.string()),
        ("match_date", pa.string()),
        ("event_name", pa.string()),
        ("team_type", pa.string()),
        ("team_a", pa.string()),
        ("team_b", pa.string()),
        ("venue_id", pa.string()),
        ("venue_name", pa.string()),
        ("venue_unique_name", pa.string()),
        ("city", pa.string()),
        ("toss_winner", pa.string()),
        ("toss_decision", pa.string()),
        ("winner", pa.string()),
        ("result_type", pa.string()),
        ("margin_runs", pa.int32()),
        ("margin_wickets", pa.int32()),
        ("scheduled_overs", pa.int16()),
        ("balls_per_over", pa.int8()),
        ("innings_count", pa.int8()),
        ("innings_totals_json", pa.string()),
    ]
)

DELIVERY_SCHEMA = pa.schema(
    [
        ("match_id", pa.string()),
        ("format", pa.string()),
        ("season", pa.string()),
        ("match_date", pa.string()),
        ("event_name", pa.string()),
        ("team_type", pa.string()),
        ("venue_id", pa.string()),
        ("venue_name", pa.string()),
        ("city", pa.string()),
        ("toss_winner", pa.string()),
        ("toss_decision", pa.string()),
        ("winner", pa.string()),
        ("scheduled_overs", pa.int16()),
        ("balls_per_over", pa.int8()),
        ("innings_no", pa.int8()),
        ("innings_team", pa.string()),
        ("batting_team", pa.string()),
        ("bowling_team", pa.string()),
        ("innings_target", pa.int32()),
        ("over_number", pa.int16()),
        ("ball_in_over", pa.int16()),
        ("delivery_seq", pa.int32()),
        ("striker_id", pa.string()),
        ("striker_name", pa.string()),
        ("striker_unique_name", pa.string()),
        ("striker_hand", pa.string()),
        ("non_striker_id", pa.string()),
        ("non_striker_name", pa.string()),
        ("bowler_id", pa.string()),
        ("bowler_name", pa.string()),
        ("batter_runs", pa.int8()),
        ("extras_total", pa.int8()),
        ("total_runs", pa.int8()),
        ("extras_wides", pa.int8()),
        ("extras_noballs", pa.int8()),
        ("extras_byes", pa.int8()),
        ("extras_legbyes", pa.int8()),
        ("extras_penalty", pa.int8()),
        ("wicket_count", pa.int8()),
        ("wicket_types", pa.string()),
        ("dismissed_players", pa.string()),
        ("is_legal", pa.bool_()),
        ("is_dot_ball", pa.bool_()),
        ("is_boundary", pa.bool_()),
        ("batting_position", pa.int8()),
    ]
)


def _read_register(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def _name_key(name: str | None) -> str:
    return " ".join((name or "").casefold().split())


def _person_details(
    name: str | None,
    registry: dict[str, str],
    people_by_id: dict[str, dict[str, str]],
    people_by_name: dict[str, dict[str, str]],
) -> tuple[str | None, str | None, str | None]:
    identifier = registry.get(name or "")
    person = people_by_id.get(identifier or "") or people_by_name.get(_name_key(name))
    if person is not None:
        identifier = identifier or person.get("identifier")
    return (
        identifier,
        (person or {}).get("name") or name,
        (person or {}).get("unique_name"),
    )


def _load_handedness(path: Path) -> dict[str, str]:
    if not path.exists():
        LOGGER.info(
            "No player_handedness.csv supplied; batter_hand will be null until "
            "a verified batting_hand mapping is provided."
        )
        return {}
    rows = _read_register(path)
    if not rows or "identifier" not in rows[0] or "batting_hand" not in rows[0]:
        raise ValueError(
            f"{path} must have identifier and batting_hand columns "
            "(batting_hand values: LHB or RHB)."
        )
    hands: dict[str, str] = {}
    for row in rows:
        hand = row["batting_hand"].strip().upper()
        if hand not in {"LHB", "RHB"}:
            raise ValueError(
                f"Invalid batting_hand {row['batting_hand']!r} for {row['identifier']!r}; "
                "expected LHB or RHB."
            )
        hands[row["identifier"].strip()] = hand
    return hands


def _int(value: Any, default: int = 0) -> int:
    return int(value) if value is not None else default


def _event_name(info: dict[str, Any]) -> str | None:
    event = info.get("event")
    if isinstance(event, dict):
        return event.get("name")
    return event if isinstance(event, str) else None


def _get_match_date(info: dict[str, Any]) -> str | None:
    dates = info.get("dates") or []
    return str(dates[0]) if dates else None


def _innings_totals(innings: list[dict[str, Any]]) -> list[int]:
    totals: list[int] = []
    for inning in innings:
        total = sum(
            _int(delivery.get("runs", {}).get("total"))
            for over in inning.get("overs", [])
            for delivery in over.get("deliveries", [])
        )
        totals.append(total)
    return totals


def _target_for_innings(format_name: str, index: int, totals: list[int]) -> int | None:
    if format_name != "test" and index == 1 and totals:
        return totals[0] + 1
    if format_name == "test" and index == 3 and len(totals) >= 3:
        return totals[0] + totals[2] - totals[1] + 1
    return None


def _iter_match_rows(
    document: dict[str, Any],
    match_id: str,
    format_name: str,
    people_by_id: dict[str, dict[str, str]],
    people_by_name: dict[str, dict[str, str]],
    venues_by_id: dict[str, dict[str, str]],
    handedness: dict[str, str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    info = document.get("info", {})
    registry = info.get("registry", {})
    player_registry = registry.get("people", {})
    venue_registry = registry.get("venues", {})
    venue_name = info.get("venue")
    venue_id = venue_registry.get(venue_name or "")
    venue = venues_by_id.get(venue_id or "", {})
    teams = info.get("teams") or []
    innings = document.get("innings") or []
    totals = _innings_totals(innings)
    outcome = info.get("outcome") or {}
    margin = outcome.get("by") or {}
    toss = info.get("toss") or {}
    overs_value = info.get("overs")
    scheduled_overs = _int(overs_value) if overs_value is not None else None
    balls_per_over = _int(info.get("balls_per_over"), 6)
    result_type = next(iter(margin), None)

    match_row = {
        "match_id": match_id,
        "format": format_name,
        "match_type": info.get("match_type"),
        "gender": info.get("gender"),
        "season": str(info.get("season")) if info.get("season") is not None else None,
        "match_date": _get_match_date(info),
        "event_name": _event_name(info),
        "team_type": info.get("team_type"),
        "team_a": teams[0] if teams else None,
        "team_b": teams[1] if len(teams) > 1 else None,
        "venue_id": venue_id,
        "venue_name": venue.get("name") or venue_name,
        "venue_unique_name": venue.get("unique_name"),
        "city": info.get("city"),
        "toss_winner": toss.get("winner"),
        "toss_decision": toss.get("decision"),
        "winner": outcome.get("winner"),
        "result_type": result_type or outcome.get("result"),
        "margin_runs": _int(margin.get("runs")) if margin.get("runs") is not None else None,
        "margin_wickets": (
            _int(margin.get("wickets")) if margin.get("wickets") is not None else None
        ),
        "scheduled_overs": scheduled_overs,
        "balls_per_over": balls_per_over,
        "innings_count": len(innings),
        "innings_totals_json": json.dumps(totals, separators=(",", ":")),
    }

    rows: list[dict[str, Any]] = []
    for innings_index, inning in enumerate(innings):
        batting_team = inning.get("team")
        bowling_team = next((team for team in teams if team != batting_team), None)
        innings_target = _target_for_innings(format_name, innings_index, totals)
        batter_order: dict[str, int] = {}
        delivery_seq = 0
        for over in inning.get("overs", []):
            over_number = _int(over.get("over")) + 1
            ball_in_over = 0
            for delivery in over.get("deliveries", []):
                delivery_seq += 1
                ball_in_over += 1
                batter_name = delivery.get("batter")
                non_striker_name = delivery.get("non_striker")
                bowler_name = delivery.get("bowler")
                striker_id, striker_display, striker_unique = _person_details(
                    batter_name, player_registry, people_by_id, people_by_name
                )
                non_striker_id, non_striker_display, _ = _person_details(
                    non_striker_name, player_registry, people_by_id, people_by_name
                )
                bowler_id, bowler_display, _ = _person_details(
                    bowler_name, player_registry, people_by_id, people_by_name
                )
                batter_key = striker_id or _name_key(batter_name)
                if batter_key and batter_key not in batter_order:
                    batter_order[batter_key] = len(batter_order) + 1

                extras = delivery.get("extras") or {}
                wickets = delivery.get("wickets") or []
                runs = delivery.get("runs") or {}
                wide_runs = _int(extras.get("wides"))
                noball_runs = _int(extras.get("noballs"))
                byes = _int(extras.get("byes"))
                legbyes = _int(extras.get("legbyes"))
                penalty = _int(extras.get("penalty"))
                is_legal = wide_runs == 0 and noball_runs == 0
                batter_runs = _int(runs.get("batter"))
                row = {
                    "match_id": match_id,
                    "format": format_name,
                    "season": match_row["season"],
                    "match_date": match_row["match_date"],
                    "event_name": match_row["event_name"],
                    "team_type": match_row["team_type"],
                    "venue_id": venue_id,
                    "venue_name": match_row["venue_name"],
                    "city": match_row["city"],
                    "toss_winner": match_row["toss_winner"],
                    "toss_decision": match_row["toss_decision"],
                    "winner": match_row["winner"],
                    "scheduled_overs": scheduled_overs,
                    "balls_per_over": balls_per_over,
                    "innings_no": innings_index + 1,
                    "innings_team": batting_team,
                    "batting_team": batting_team,
                    "bowling_team": bowling_team,
                    "innings_target": innings_target,
                    "over_number": over_number,
                    "ball_in_over": ball_in_over,
                    "delivery_seq": delivery_seq,
                    "striker_id": striker_id,
                    "striker_name": striker_display,
                    "striker_unique_name": striker_unique,
                    "striker_hand": handedness.get(striker_id or ""),
                    "non_striker_id": non_striker_id,
                    "non_striker_name": non_striker_display,
                    "bowler_id": bowler_id,
                    "bowler_name": bowler_display,
                    "batter_runs": batter_runs,
                    "extras_total": _int(runs.get("extras")),
                    "total_runs": _int(runs.get("total")),
                    "extras_wides": wide_runs,
                    "extras_noballs": noball_runs,
                    "extras_byes": byes,
                    "extras_legbyes": legbyes,
                    "extras_penalty": penalty,
                    "wicket_count": len(wickets),
                    "wicket_types": "|".join(
                        str(wicket.get("kind", "unknown")) for wicket in wickets
                    ),
                    "dismissed_players": "|".join(
                        str(wicket.get("player_out", ""))
                        for wicket in wickets
                        if wicket.get("player_out")
                    ),
                    "is_legal": is_legal,
                    "is_dot_ball": is_legal and _int(runs.get("total")) == 0,
                    "is_boundary": batter_runs in {4, 6},
                    "batting_position": batter_order[batter_key] if batter_key else None,
                }
                rows.append(row)
    return match_row, rows


def build_parquet(
    input_dir: Path,
    output_dir: Path,
    batch_size: int = 50_000,
) -> tuple[int, int]:
    if batch_size < 1:
        raise ValueError("batch_size must be greater than zero.")
    for archive_name in ARCHIVES.values():
        if not (input_dir / archive_name).is_file():
            raise FileNotFoundError(f"Required Cricsheet archive not found: {input_dir / archive_name}")
    people_path = input_dir / "people.csv"
    venues_path = input_dir / "venues.csv"
    if not people_path.is_file() or not venues_path.is_file():
        raise FileNotFoundError("people.csv and venues.csv must be present in the input directory.")

    output_dir.mkdir(parents=True, exist_ok=True)
    people = _read_register(people_path)
    venues = _read_register(venues_path)
    people_by_id = {row["identifier"]: row for row in people if row.get("identifier")}
    people_by_name = {
        _name_key(row.get("unique_name") or row.get("name")): row
        for row in people
        if row.get("unique_name") or row.get("name")
    }
    venues_by_id = {row["identifier"]: row for row in venues if row.get("identifier")}
    handedness = _load_handedness(input_dir / "player_handedness.csv")

    matches_path = output_dir / "matches.parquet"
    raw_deliveries_path = output_dir / "deliveries_raw.parquet"
    matches: list[dict[str, Any]] = []
    batch: list[dict[str, Any]] = []
    match_count = 0
    delivery_count = 0
    writer: pq.ParquetWriter | None = None

    try:
        for format_name, archive_name in ARCHIVES.items():
            archive_path = input_dir / archive_name
            LOGGER.info("Reading %s", archive_path.name)
            with zipfile.ZipFile(archive_path) as archive:
                json_files = sorted(
                    name for name in archive.namelist() if name.lower().endswith(".json")
                )
                LOGGER.info("Found %s match files in %s", len(json_files), archive_path.name)
                for file_name in json_files:
                    document = json.loads(archive.read(file_name))
                    match_id = f"{format_name}:{Path(file_name).stem}"
                    match_row, rows = _iter_match_rows(
                        document,
                        match_id,
                        format_name,
                        people_by_id,
                        people_by_name,
                        venues_by_id,
                        handedness,
                    )
                    matches.append(match_row)
                    batch.extend(rows)
                    match_count += 1
                    delivery_count += len(rows)
                    if len(batch) >= batch_size:
                        table = pa.Table.from_pylist(batch, schema=DELIVERY_SCHEMA)
                        if writer is None:
                            writer = pq.ParquetWriter(
                                raw_deliveries_path,
                                DELIVERY_SCHEMA,
                                compression="zstd",
                                use_dictionary=True,
                            )
                        writer.write_table(table)
                        batch.clear()
                    if match_count % 250 == 0:
                        LOGGER.info("Parsed %s matches (%s deliveries)", match_count, delivery_count)
        if batch:
            table = pa.Table.from_pylist(batch, schema=DELIVERY_SCHEMA)
            if writer is None:
                writer = pq.ParquetWriter(
                    raw_deliveries_path,
                    DELIVERY_SCHEMA,
                    compression="zstd",
                    use_dictionary=True,
                )
            writer.write_table(table)
        if writer is None:
            raise ValueError("The archives contained no match JSON files.")
    finally:
        if writer is not None:
            writer.close()

    pq.write_table(
        pa.Table.from_pylist(matches, schema=MATCH_SCHEMA),
        matches_path,
        compression="zstd",
        use_dictionary=True,
    )
    LOGGER.info(
        "Wrote %s matches to %s and %s deliveries to %s",
        match_count,
        matches_path,
        delivery_count,
        raw_deliveries_path,
    )
    return match_count, delivery_count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--batch-size", type=int, default=50_000)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    build_parquet(args.input_dir.resolve(), args.output_dir.resolve(), args.batch_size)


if __name__ == "__main__":
    main()
