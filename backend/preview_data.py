from __future__ import annotations

import argparse
import csv
from itertools import chain, islice
import os
from pathlib import Path


DEFAULT_DATA_DIR = Path(os.environ.get("CORA_DATA_DIR", Path(__file__).resolve().parent.parent / "data" / "cora"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Make a compact TSV preview of the wide Cora content file")
    parser.add_argument("--input", type=Path, default=DEFAULT_DATA_DIR / "cora.content")
    parser.add_argument("--out", type=Path, default=Path("cora-preview.tsv"))
    parser.add_argument("--rows", type=int, default=30, help="Number of papers to include")
    parser.add_argument("--features", type=int, default=20, help="Number of word feature columns to include")
    args = parser.parse_args()

    with args.input.open(encoding="utf-8") as source:
        first = source.readline().split()
        feature_total = len(first) - 2
        feature_count = min(max(args.features, 0), feature_total)
        header = ["paper_id", *(f"word_{i:04d}" for i in range(feature_count)), "topic"]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8", newline="") as destination:
            writer = csv.writer(destination, delimiter="\t")
            writer.writerow(header)
            rows_written = 0
            for line in islice(chain([" ".join(first)], source), max(args.rows, 0)):
                if not line.strip():
                    continue
                row = line.split()
                writer.writerow([row[0], *row[1 : 1 + feature_count], row[-1]])
                rows_written += 1
    print(f"Wrote {rows_written} papers and {feature_count}/{feature_total} word features to {args.out.resolve()}")


if __name__ == "__main__":
    main()
