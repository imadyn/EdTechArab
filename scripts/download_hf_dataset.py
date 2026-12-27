"""Download and export the Hugging Face dataset `arbml/arabic_text_diacritization` for FiboTri-Tachkil.

Exports splits to `data/hf_arabic_text_diacritization/`:
  - train.txt      (from split 'train', column 'diaritized')
  - val.txt        (from split 'validation', column 'diaritized')
  - test.txt       (from split 'test', column 'diaritized')
  - metadata.json  (row counts, columns, disk paths, and overlap vs data/tashkeela/)

Usage:
    python scripts/download_hf_dataset.py
"""

from __future__ import annotations

import json
import os
import sys
from typing import Dict, Set

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_ID = "arbml/arabic_text_diacritization"
OUT_DIR = os.path.join(PROJECT_ROOT, "data", "hf_arabic_text_diacritization")
TASHKEELA_DIR = os.path.join(PROJECT_ROOT, "data", "tashkeela")

SPLIT_MAP = {
    "train": "train.txt",
    "validation": "val.txt",
    "test": "test.txt",
}


def _pick_diacritized_column(column_names) -> str:
    # Note: the upstream HF dataset spells the vocalized column 'diaritized' (without 'c').
    for candidate in ("diaritized", "diacritized", "vocalized", "text"):
        if candidate in column_names:
            return candidate
    raise KeyError(f"No usable text column found in {list(column_names)}")


def _read_lines_set(path: str) -> Set[str]:
    if not os.path.isfile(path):
        return set()
    with open(path, "r", encoding="utf-8") as f:
        return {ln.strip() for ln in f if ln.strip()}


def main() -> None:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "The 'datasets' package is not installed. Run: python -m pip install datasets"
        ) from exc

    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"Downloading {DATASET_ID} from Hugging Face...", flush=True)
    ds = load_dataset(DATASET_ID)

    splits_info: Dict[str, dict] = {}
    overlap_info: Dict[str, dict] = {}

    for split_name, out_filename in SPLIT_MAP.items():
        if split_name not in ds:
            print(f"Skipping missing split: {split_name}", flush=True)
            continue
        split_ds = ds[split_name]
        col = _pick_diacritized_column(split_ds.column_names)
        out_path = os.path.join(OUT_DIR, out_filename)
        exported_lines: Set[str] = set()
        non_empty_count = 0

        with open(out_path, "w", encoding="utf-8") as wf:
            for row in split_ds:
                val = (row.get(col) or "").replace("\r", " ").replace("\n", " ").strip()
                if not val:
                    continue
                wf.write(val + "\n")
                non_empty_count += 1
                exported_lines.add(val)

        file_bytes = os.path.getsize(out_path)
        splits_info[split_name] = {
            "output_file": out_filename,
            "path": out_path,
            "rows": len(split_ds),
            "exported_non_empty": non_empty_count,
            "unique_lines": len(exported_lines),
            "bytes": file_bytes,
            "columns": list(split_ds.column_names),
            "exported_column": col,
        }

        tash_path = os.path.join(TASHKEELA_DIR, out_filename)
        tash_lines = _read_lines_set(tash_path)
        if tash_lines:
            common = len(exported_lines & tash_lines)
            overlap_info[out_filename] = {
                "hf_unique_lines": len(exported_lines),
                "tashkeela_unique_lines": len(tash_lines),
                "exact_common_lines": common,
                "overlap_pct_of_hf": round(100.0 * common / max(len(exported_lines), 1), 2),
                "overlap_pct_of_tashkeela": round(100.0 * common / max(len(tash_lines), 1), 2),
            }
        print(
            f"Exported split '{split_name}' (col='{col}') -> {out_path} "
            f"({non_empty_count} lines, {file_bytes:,} bytes)",
            flush=True,
        )

    meta = {
        "dataset_id": DATASET_ID,
        "output_dir": OUT_DIR,
        "splits": splits_info,
        "overlap_vs_data_tashkeela": overlap_info,
    }
    meta_path = os.path.join(OUT_DIR, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as mf:
        json.dump(meta, mf, indent=2, ensure_ascii=False)

    print(f"\nMetadata saved to {meta_path}")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
