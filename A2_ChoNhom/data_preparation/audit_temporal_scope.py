"""Summarize timestamp coverage in the Bluesky relation CSV and analysis cohort.

Run from the packaged project: python data_preparation/audit_temporal_scope.py
The optional project root supplies data/BlueSky_dataset.csv and
data/users_text_4506.csv. Output contains aggregate counts and input hashes.
"""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


RELATIONS = Path("data/BlueSky_dataset.csv")
COHORT = Path("data/users_text_4506.csv")
CREATION_COLUMN_NAMES = {
    "created_at", "createdat", "follow_created_at", "followcreatedat",
    "edge_created_at", "edgecreatedat", "formation_time", "follow_time",
}


def require_columns(reader, required, path):
    missing = set(required).difference(reader.fieldnames or ())
    if missing:
        raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")


def fingerprint(root, relative_path):
    path = root / relative_path
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    return {
        "file": relative_path.as_posix(),
        "bytes": path.stat().st_size,
        "sha256": digest,
    }


def read_cohort(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        require_columns(reader, ("handle",), path)
        handles = {row["handle"].strip().lower() for row in reader}
    return handles.difference({""})


def summarize_timestamps(by_target):
    raw_values = set().union(*(counts.keys() for counts in by_target.values()))
    raw_values.discard("")
    parsed = []
    invalid_values = 0
    for value in raw_values:
        try:
            parsed.append(datetime.fromisoformat(value))
        except ValueError:
            invalid_values += 1
    timezone_modes = {value.utcoffset() is not None for value in parsed}
    comparable = bool(parsed) and len(timezone_modes) == 1

    return {
        "targets_with_relation_rows": len(by_target),
        "targets_with_two_or_more_relation_rows": sum(
            sum(counts.values()) >= 2 for counts in by_target.values()
        ),
        "targets_with_one_distinct_nonempty_timestamp": sum(
            len(counts) - ("" in counts) == 1 for counts in by_target.values()
        ),
        "targets_with_multiple_distinct_nonempty_timestamps": sum(
            len(counts) - ("" in counts) > 1 for counts in by_target.values()
        ),
        "rows_with_blank_timestamp": sum(counts.get("", 0) for counts in by_target.values()),
        "distinct_nonempty_timestamps": len(raw_values),
        "distinct_unparseable_timestamps": invalid_values,
        "timestamp_min": min(parsed).isoformat(sep=" ") if comparable else None,
        "timestamp_max": max(parsed).isoformat(sep=" ") if comparable else None,
        "timestamps_include_timezone_offset": timezone_modes == {True},
        "timestamps_mix_offset_aware_and_naive": len(timezone_modes) > 1,
    }


def audit(root):
    users = read_cohort(root / COHORT)
    relations_path = root / RELATIONS
    raw_by_target = defaultdict(Counter)
    cohort_by_target = defaultdict(Counter)
    directed_edges = set()
    counts = Counter()

    with relations_path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        require_columns(reader, ("FechaHora", "handle", "handleSeguidor"), relations_path)
        fields = reader.fieldnames
        for row in reader:
            counts["raw_rows"] += 1
            target = row["handle"].strip().lower()
            source = row["handleSeguidor"].strip().lower()
            stamp = row["FechaHora"].strip()
            if target:
                raw_by_target[target][stamp] += 1
            if not source or not target:
                counts["rows_with_blank_endpoint"] += 1
                continue
            if source not in users or target not in users:
                continue
            if source == target:
                counts["cohort_self_loop_rows"] += 1
                continue
            counts["cohort_nonself_relation_rows"] += 1
            cohort_by_target[target][stamp] += 1
            directed_edges.add((source, target))

    dyads = {tuple(sorted(edge)) for edge in directed_edges}
    raw_timestamps = summarize_timestamps(raw_by_target)
    cohort_timestamps = summarize_timestamps(cohort_by_target)
    event_time_columns = [
        name for name in fields if name.strip().lower() in CREATION_COLUMN_NAMES
    ]
    return {
        "inputs": [fingerprint(root, path) for path in (RELATIONS, COHORT)],
        "relationship_csv_columns": fields,
        "direction": "handleSeguidor -> handle",
        "timestamp_column": "FechaHora",
        "candidate_relation_creation_time_columns": event_time_columns,
        "raw": {
            "relation_rows": counts["raw_rows"],
            "rows_with_blank_endpoint": counts["rows_with_blank_endpoint"],
            **raw_timestamps,
        },
        "cohort": {
            "accounts": len(users),
            "nonself_relation_rows": counts["cohort_nonself_relation_rows"],
            "self_loop_rows_excluded": counts["cohort_self_loop_rows"],
            "distinct_directed_edges": len(directed_edges),
            "distinct_dyads": len(dyads),
            **cohort_timestamps,
        },
        "interpretation": [
            "One shared FechaHora per target with many distinct followers is consistent with "
            "target-level collection timing. Audit data alone do not verify the field definition.",
            "The observed input does not provide verified edge-creation timestamps or repeated "
            "snapshots for this cohort. These data support directed snapshot reconstruction.",
            "Temporal evaluation requires independently verified edge creation times or comparable "
            "longitudinal snapshots, together with feature values available by the cutoff.",
        ],
    }


def write_result(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False,
        ) as temp:
            temp_path = Path(temp.name)
            json.dump(result, temp, ensure_ascii=False, indent=2)
            temp.write("\n")
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root", type=Path, default=Path(os.environ.get("A2_PROJECT_ROOT", Path(__file__).resolve().parents[1])).expanduser().resolve(),
        help="directory containing data/ (default: A2_PROJECT_ROOT or source root)",
    )
    parser.add_argument(
        "--out", type=Path,
        help="output JSON (default: PROJECT_ROOT/results_final/temporal_scope.json)",
    )
    args = parser.parse_args()
    root = args.project_root.resolve()
    output = (args.out or root / "results_final/temporal_scope.json").resolve()
    if output in {(root / path).resolve() for path in (RELATIONS, COHORT)}:
        parser.error("output must not replace an input")
    report = audit(root)
    write_result(output, report)
    print(f"Temporal scope audit written to {output}")


if __name__ == "__main__":
    main()

