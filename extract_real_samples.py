#!/usr/bin/env python3
"""Extract 8 genuine, episode-aware ConverterIQ demo JSONs from the existing TEST split.

Standard library only. Never alters the source JSON, split manifest, or existing demo files.

Example:
  python extract_real_samples.py --manifest /path/to/split_manifest.csv \
      --raw /path/to/id_mea_2.json --out /path/to/real_candidates

Use --plan-only to inspect selected blocks without scanning the large JSON file.
"""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

# One verified representative physical fault ID for each product class.
FAULTS = {
    "ac_grid_short_circuit": 1,
    "grid_phase_disconnection": 13,
    "grid_disturbance": 20,
    "harmonic_distortion": 32,
    "dc_bus_voltage_abnormality": 39,
    "dc_bus_short_circuit": 42,
    "igbt_driver_fault": 46,
}
MIN_HEALTHY = 8
MIN_FAULT = 5
MAX_TIME_GAP_SECONDS = 2.5


def manifest_blocks(path):
    """Read metadata sequentially and store only full blocks for eligible fault IDs."""
    target_ids = set(FAULTS.values())
    blocks = []
    group = []
    last_block_id = None
    last_row_id = -1
    total_rows = 0
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"row_id", "timestamp", "id_error", "block_id", "split", "is_valid"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Manifest missing columns: {required - set(reader.fieldnames or [])}")
        for r in reader:
            row = {
                "row_id": int(r["row_id"]),
                "timestamp": float(r["timestamp"]),
                "id_error": int(r["id_error"]),
                "block_id": int(r["block_id"]),
                "split": r["split"].strip(),
                "is_valid": r["is_valid"].strip().lower() == "true",
            }
            if row["row_id"] != last_row_id + 1:
                raise ValueError(f"Manifest row_id gap/reordering near {row['row_id']}")
            last_row_id = row["row_id"]
            total_rows += 1
            if last_block_id is not None and row["block_id"] != last_block_id:
                blocks.append(group)
                group = []
            group.append(row)
            last_block_id = row["block_id"]
    if group:
        blocks.append(group)
    return blocks, total_rows


def clean_block(rows, fault_id):
    if not rows or any(r["split"] != "test" or not r["is_valid"] for r in rows):
        return False
    labels = [r["id_error"] for r in rows]
    if fault_id not in labels:
        return False
    first_fault = labels.index(fault_id)
    if first_fault < MIN_HEALTHY or len(labels) - first_fault < MIN_FAULT:
        return False
    if any(l != 0 for l in labels[:first_fault]) or any(l != fault_id for l in labels[first_fault:]):
        return False
    if any((b["row_id"] - a["row_id"] != 1 or
            not 0 < b["timestamp"] - a["timestamp"] <= MAX_TIME_GAP_SECONDS)
           for a, b in zip(rows, rows[1:])):
        return False
    return True


def choose_samples(blocks):
    chosen = {}
    used = set()
    for name, fault_id in FAULTS.items():
        candidates = [b for b in blocks if clean_block(b, fault_id)]
        if not candidates:
            raise ValueError(f"No continuous, fully valid test block for id_error={fault_id}")
        # Prefer enough genuine fault records, a manageable healthy lead-in, and deterministic ordering.
        candidates.sort(key=lambda b: (
            -(sum(r["id_error"] == fault_id for r in b)),
            abs(sum(r["id_error"] == 0 for r in b) - 18),
            b[0]["row_id"],
        ))
        b = next((x for x in candidates if x[0]["block_id"] not in used), None)
        if b is None:
            raise ValueError(f"Unique block not found for {name}")
        chosen[name] = b
        used.add(b[0]["block_id"])
    # Healthy demo must contain ONLY real healthy records and belong to the test split.
    healthy_candidates = []
    for b in blocks:
        if not b or b[0]["block_id"] in used or any(r["split"] != "test" for r in b):
            continue
        healthy = []
        for r in b:
            if r["id_error"] != 0:
                break
            healthy.append(r)
        if len(healthy) < 20 or not all(r["is_valid"] for r in healthy[:20]):
            continue
        selected = healthy[:20]
        if all(0 < y["timestamp"] - x["timestamp"] <= MAX_TIME_GAP_SECONDS
               for x, y in zip(selected, selected[1:])):
            healthy_candidates.append(selected)
    if not healthy_candidates:
        raise ValueError("No suitable healthy-only 20-record test segment found")
    healthy_candidates.sort(key=lambda b: b[0]["row_id"])
    chosen = {"healthy": healthy_candidates[0], **chosen}
    return chosen


def stream_json_array(path, chunk_size=1024 * 1024):
    """Iterate records from a potentially huge UTF-8 JSON array with bounded memory."""
    decoder = json.JSONDecoder()
    with path.open("r", encoding="utf-8") as f:
        buffer = ""
        pos = 0
        eof = False
        def refill():
            nonlocal buffer, pos, eof
            buffer = buffer[pos:]
            pos = 0
            data = f.read(chunk_size)
            if data:
                buffer += data
            else:
                eof = True
        refill()
        while True:
            while pos >= len(buffer) and not eof:
                refill()
            while pos < len(buffer) and buffer[pos].isspace():
                pos += 1
            if pos < len(buffer):
                break
            if eof:
                raise ValueError("Empty JSON file")
        if buffer[pos] != "[":
            raise ValueError("Source must be a top-level JSON array")
        pos += 1
        while True:
            while True:
                while pos < len(buffer) and (buffer[pos].isspace() or buffer[pos] == ","):
                    pos += 1
                if pos < len(buffer) or eof:
                    break
                refill()
            if pos >= len(buffer):
                raise ValueError("Unexpected end of JSON array")
            if buffer[pos] == "]":
                return
            while True:
                try:
                    record, end = decoder.raw_decode(buffer, pos)
                    pos = end
                    break
                except json.JSONDecodeError:
                    if eof:
                        raise ValueError("Invalid or incomplete JSON record") from None
                    refill()
            if not isinstance(record, dict):
                raise ValueError("Expected JSON objects inside source array")
            yield record


def export(chosen, raw_path, out_dir, total_rows):
    wanted = {r["row_id"]: (name, r) for name, rows in chosen.items() for r in rows}
    if len(wanted) != sum(map(len, chosen.values())):
        raise ValueError("Selected sample rows overlap")
    selected = {name: [] for name in chosen}
    last_needed = max(wanted)
    seen = 0
    for i, record in enumerate(stream_json_array(raw_path)):
        if i > last_needed:
            break
        entry = wanted.get(i)
        if entry is None:
            continue
        name, m = entry
        if int(record.get("id_error", -999)) != m["id_error"]:
            raise ValueError(f"id_error mismatch at row {i}")
        if not math.isclose(float(record["timestamp"]), m["timestamp"], rel_tol=0, abs_tol=0.02):
            raise ValueError(f"timestamp mismatch at row {i}")
        values = record.get("mea_value")
        if not isinstance(values, list) or len(values) != 60 or not all(
            isinstance(v, (int, float)) and math.isfinite(v) for v in values
        ):
            raise ValueError(f"Invalid 60-value waveform at row {i}")
        selected[name].append(record)
        seen += 1
    if seen != len(wanted):
        raise ValueError(f"Found {seen}/{len(wanted)} records in raw JSON; source/manifest may differ")
    # All validation done before writing. Use a dedicated output directory, refuse overwrites.
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"source_manifest": str(raw_manifest_path), "source_json": str(raw_path),
              "selection": "original test blocks only; physical labels preserved; no resplitting",
              "records_in_manifest": total_rows, "samples": {}}
    for name, rows in chosen.items():
        filename = f"episode_{name}.json"
        path = out_dir / filename
        with path.open("w", encoding="utf-8") as f:
            json.dump(selected[name], f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
        report["samples"][name] = {
            "file": filename,
            "block_id": rows[0]["block_id"],
            "split": "test",
            "row_id_first": rows[0]["row_id"],
            "row_id_last": rows[-1]["row_id"],
            "records": len(rows),
            "original_id_error_counts": dict(Counter(r["id_error"] for r in rows)),
            "time_start": rows[0]["timestamp"],
            "time_end": rows[-1]["timestamp"],
        }
    with (out_dir / "validation_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(f"\nCreated 8 original-data JSON samples and a validation report in: {out_dir}")
    print("No existing backend/frontend samples were modified.")


def print_plan(chosen):
    print("Selected candidates from ORIGINAL TEST split (no resplitting):")
    for name, rows in chosen.items():
        counts = dict(Counter(r["id_error"] for r in rows))
        print(f"  {name:31} block={rows[0]['block_id']:5d} "
              f"rows={rows[0]['row_id']:6d}-{rows[-1]['row_id']:6d} "
              f"n={len(rows):2d} labels={counts}")


def main():
    global raw_manifest_path
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True, help="Existing CSV from episode-aware CNN split")
    p.add_argument("--raw", type=Path, help="Original Zenodo id_mea_2.json (required unless --plan-only)")
    p.add_argument("--out", type=Path, default=Path("real_candidates"))
    p.add_argument("--plan-only", action="store_true")
    args = p.parse_args()
    raw_manifest_path = args.manifest.expanduser().resolve()
    if not raw_manifest_path.is_file():
        p.error(f"Manifest not found: {raw_manifest_path}")
    blocks, nrows = manifest_blocks(raw_manifest_path)
    chosen = choose_samples(blocks)
    print_plan(chosen)
    if args.plan_only:
        return
    if args.raw is None:
        p.error("--raw is required unless --plan-only")
    raw = args.raw.expanduser().resolve()
    if not raw.is_file():
        p.error(f"Original JSON not found: {raw}")
    export(chosen, raw, args.out.expanduser().resolve(), nrows)


if __name__ == "__main__":
    main()
