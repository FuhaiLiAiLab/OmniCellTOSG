#!/usr/bin/env python3
"""Generate dataset upload exclusions independently of the label-mapping pipeline."""
import argparse
import os
from pathlib import Path

START = "# BEGIN managed dataset upload exclusions"
END = "# END managed dataset upload exclusions"
PATTERNS = (
    "/last_query_result.csv", "/cell_metadata.csv", "/cell_metadata.parquet",
    "/.build_state/", "/metadata/", "/imports/", "/mapping_tables/",
    "/field_uniques/", "/mapping_table/", "/label_mapping_work/",
    "/dataset_manifest.json", "/label_mapping_manifest.json",
    "/processing_log.csv", "/build_errors.jsonl", "/build_warnings.jsonl", "/logs/", "/secrets/",
    "*.log", "*.tmp", "__pycache__/", "/*.ipynb",
)


def generate_dataset_gitignore(dataset_dir):
    """Keep final mapped CSV/Parquet, expression matrices and loader reference tables."""
    root = Path(dataset_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    path = root / ".gitignore"
    previous = path.read_text(encoding="utf-8-sig") if path.exists() else ""
    block = START + "\n" + "\n".join(PATTERNS) + "\n" + END
    if START in previous or END in previous:
        if previous.count(START) != 1 or previous.count(END) != 1 or previous.index(START) > previous.index(END):
            raise ValueError("Malformed managed .gitignore block; fix it before regenerating")
        start, end = previous.index(START), previous.index(END) + len(END)
        text = previous[:start] + block + previous[end:]
    else:
        text = previous.rstrip() + ("\n\n" if previous.strip() else "") + block + "\n"
    if text != previous:
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", type=Path)
    args = parser.parse_args()
    print(f"Generated {generate_dataset_gitignore(args.dataset_dir)}")


if __name__ == "__main__":
    main()
