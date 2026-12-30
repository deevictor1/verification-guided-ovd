#!/usr/bin/env python3
"""Summarise a per-image CSV using the original pooled paired analysis."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.statistics import pooled_paired_summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", type=Path)
    args = parser.parse_args()
    with args.csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    summary = pooled_paired_summary(
        [float(row["baseline_ap"]) for row in rows],
        [float(row["adapted_ap"]) for row in rows],
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
