"""Atomic manifests, immutable metadata snapshots and resumable NPY parts."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil

import numpy as np


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def safe_component(value):
    value = str(value)
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", value)[:80] or "unknown"
    if cleaned != value:
        cleaned += "_" + hashlib.sha256(value.encode()).hexdigest()[:10]
    return cleaned


def next_batch_id(output):
    today = datetime.now(timezone.utc).strftime("%Y%m%d")
    directory = Path(output) / ".build_state"
    existing = [int(p.name.split("_")[1]) for p in directory.glob(today + "_*")
                if re.fullmatch(today + r"_\d+", p.name)]
    return f"{today}_{max(existing, default=0) + 1:03d}"


def publish_aliases(output, metadata):
    """Repair compatibility filenames from the authoritative manifest snapshot."""
    if not metadata:
        return
    output = Path(output)
    for extension in ("csv", "parquet"):
        source = output / metadata[extension]
        target = output / f"cell_metadata.{extension}"
        if target.exists() and os.path.samefile(source, target):
            continue
        temporary = target.with_name(target.name + ".tmp")
        temporary.unlink(missing_ok=True)
        try:
            os.link(source, temporary)
        except OSError:
            shutil.copyfile(source, temporary)
        os.replace(temporary, target)


class PartWriter:
    """Only a commit JSON makes a shard durable; orphaned temporary writes retry."""

    def __init__(self, output, state, n_columns, part_size):
        self.output = Path(output)
        self.state = state
        self.directory = self.output / ".build_state" / state["batch_id"]
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.output / "expression_matrix").mkdir(exist_ok=True)
        self.n_columns, self.part_size = n_columns, part_size
        self.parts = []
        self.cursor = dict(file_index=0, row=0)
        self.counts = {}
        self.rows, self.records = [], []
        self.group = None
        for index, path in enumerate(sorted(self.directory.glob("part-*.json"))):
            if path.name != f"part-{index:06d}.json":
                raise ValueError("Noncontiguous part commits")
            part = read_json(path)
            if part["batch_id"] != state["batch_id"]:
                raise ValueError("Part batch mismatch")
            matrix = np.load(self.output / part["matrix_file"], mmap_mode="r", allow_pickle=False)
            try:
                if matrix.shape != (len(part["records"]), n_columns) or matrix.dtype != np.float32:
                    raise ValueError("Committed matrix shape/dtype mismatch")
                for row, record in enumerate(part["records"]):
                    if record["matrix_file_path"] != part["matrix_file"] or record["matrix_row_idx"] != row:
                        raise ValueError("Committed row mapping mismatch")
            finally:
                matrix._mmap.close()
            key = tuple(part["group"])
            self.counts[key] = self.counts.get(key, 0) + 1
            self.parts.append(part)
            self.cursor = part["cursor"]

    def append(self, group, values, record, cursor):
        group = tuple(group)
        if self.rows and self.group != group:
            self.flush()
        self.group = group
        self.rows.append(values)
        self.records.append(record)
        self.pending_cursor = cursor
        if len(self.rows) == self.part_size:
            self.flush()

    def flush(self):
        if not self.rows:
            return
        platform, tissue_general = self.group
        platform_path = safe_component(platform)
        number = self.counts.get(self.group, 0)
        filename = (f"expression_matrix/{platform_path}/{platform_path}_{safe_component(tissue_general)}_part_"
                    f"{number:06d}_{self.state['batch_id']}.npy")
        destination = self.output / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        # An existing file without a commit is an interrupted write, never a published shard.
        temporary = destination.with_name(destination.name + ".tmp")
        with temporary.open("wb") as stream:
            np.save(stream, np.asarray(self.rows, dtype=np.float32), allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
        records = [dict(record, matrix_file_path=filename, matrix_row_idx=row)
                   for row, record in enumerate(self.records)]
        part = dict(batch_id=self.state["batch_id"], matrix_file=filename,
                    group=list(self.group), records=records, cursor=self.pending_cursor)
        atomic_json(self.directory / f"part-{len(self.parts):06d}.json", part)
        self.parts.append(part)
        self.counts[self.group] = number + 1
        self.cursor = self.pending_cursor
        self.rows, self.records = [], []

    def metadata(self):
        return [record for part in self.parts for record in part["records"]]
