#!/usr/bin/env python3
"""
Locate image files listed in a CSV by searching a directory tree.

Example (first 100 rows):
  python benchmark/locate_images.py \\
    --csv benchmark/labels2raw.csv \\
    --root data/detected_buildings \\
    --output benchmark/labels2raw_with_paths.csv \\
    --offset 0 --limit 100
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Find where each image in a CSV exists under a directory root."
    )
    parser.add_argument(
        "--csv",
        required=True,
        help="Path to input CSV containing a 'filename' column.",
    )
    parser.add_argument(
        "--root",
        required=True,
        help="Directory to search recursively for images.",
    )
    parser.add_argument(
        "--output",
        default="labels2raw_with_paths.csv",
        help="Output CSV path with located image paths.",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Starting row offset in the CSV (0-based, excluding header).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of rows to process from --offset onward.",
    )
    return parser.parse_args()


def build_filename_index(root: Path) -> Dict[str, List[Path]]:
    index: Dict[str, List[Path]] = {}
    for path in root.rglob("*"):
        if path.is_file():
            index.setdefault(path.name, []).append(path.resolve())
    return index


def main() -> None:
    args = parse_args()
    csv_path = Path(args.csv).expanduser().resolve()
    root = Path(args.root).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    if not root.exists() or not root.is_dir():
        raise NotADirectoryError(f"Search root is not a directory: {root}")

    if args.offset < 0:
        raise ValueError("--offset must be >= 0")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be > 0 when provided")

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "filename" not in reader.fieldnames:
            raise ValueError(
                f"CSV must include a 'filename' column. Found: {reader.fieldnames}"
            )
        all_rows = list(reader)
        fieldnames = list(reader.fieldnames)

    start = args.offset
    end = len(all_rows) if args.limit is None else min(len(all_rows), start + args.limit)
    rows = all_rows[start:end]
    if not rows:
        print(
            f"No rows selected for processing (offset={args.offset}, limit={args.limit}, total_rows={len(all_rows)})."
        )
        return

    print(
        f"Indexing files under: {root} (processing rows {start}..{end - 1} of {len(all_rows)})"
    )
    file_index = build_filename_index(root)
    print(f"Indexed {sum(len(v) for v in file_index.values())} files.")

    output_fields = fieldnames + ["located_path", "match_count", "match_status"]
    found = 0
    missing = 0
    duplicates = 0

    with output_path.open("w", newline="", encoding="utf-8") as out_f:
        writer = csv.DictWriter(out_f, fieldnames=output_fields)
        writer.writeheader()

        for row in rows:
            filename = (row.get("filename") or "").strip()
            matches = file_index.get(filename, [])

            row_out = dict(row)
            if not filename:
                row_out["located_path"] = ""
                row_out["match_count"] = 0
                row_out["match_status"] = "empty_filename"
            elif not matches:
                row_out["located_path"] = ""
                row_out["match_count"] = 0
                row_out["match_status"] = "missing"
                missing += 1
            elif len(matches) == 1:
                row_out["located_path"] = str(matches[0])
                row_out["match_count"] = 1
                row_out["match_status"] = "found"
                found += 1
            else:
                row_out["located_path"] = " | ".join(str(p) for p in matches)
                row_out["match_count"] = len(matches)
                row_out["match_status"] = "duplicate_name"
                duplicates += 1

            writer.writerow(row_out)

    print(f"Wrote: {output_path}")
    print(
        f"Summary -> found: {found}, missing: {missing}, duplicate_name: {duplicates}, "
        f"processed: {len(rows)}, offset: {start}, next_offset: {end}, total_rows: {len(all_rows)}"
    )


if __name__ == "__main__":
    main()
