"""
Remove rows with any blank/whitespace-only fields from a CSV.

Usage:
  python3 benchmark/filter_csv.py <input.csv> <output.csv>
"""
import csv
import sys


def filter_blank_rows(input_path: str, output_path: str) -> tuple[int, int]:
    with open(input_path, newline="", encoding="utf-8") as infile:
        reader = csv.DictReader(infile)
        all_rows = list(reader)
        fieldnames = reader.fieldnames

    total = len(all_rows)
    rows = [row for row in all_rows if all(v.strip() for v in row.values())]

    with open(output_path, "w", newline="", encoding="utf-8") as outfile:
        writer = csv.DictWriter(outfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return total, len(rows)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python filter_csv.py <input.csv> <output.csv>")
        sys.exit(1)

    input_path, output_path = sys.argv[1], sys.argv[2]
    total, kept = filter_blank_rows(input_path, output_path)
    print(f"Kept {kept}/{total} rows ({total - kept} removed)")
