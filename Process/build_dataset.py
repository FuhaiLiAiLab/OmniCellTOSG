"""Append-only, registry-driven metacell dataset construction.

The manifest is authoritative. Run one writer per output directory.
"""
import argparse
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

import anndata as ad
import numpy as np
import pandas as pd

try:
    from . import gene_mapping
    from .build_state import PartWriter, atomic_json, next_batch_id, publish_aliases, read_json
    from .registry import file_stamp, load_registry, scan_inputs, sha256_file
except ImportError:
    import gene_mapping
    from build_state import PartWriter, atomic_json, next_batch_id, publish_aliases, read_json
    from registry import file_stamp, load_registry, scan_inputs, sha256_file

COLUMN_ORDER = [
    "source", "dataset_id", "suspension_type", "cell_type", "tissue_general", "tissue",
    "disease", "development_stage", "sex", "assay", "batch", "donor_id", "n_raw_cells",
    "raw_file", "raw_file_indices", "matrix_file_path", "matrix_row_idx",
    "import_batch_id", "input_file_id",
]

def _duration(seconds):
    if seconds is None:
        return "estimating"
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class FileProgress:
    """Log-friendly progress with a recent, byte-weighted processing ETA."""

    def __init__(self, plan, initial=0):
        self.plan, self.done = plan, initial
        self.started = time.perf_counter()
        self.samples = deque(maxlen=20)
        self.remaining_bytes = sum(entry["size"] for entry in plan[initial:])
        self.report()

    def complete(self, index, seconds):
        self.done = index + 1
        size = self.plan[index]["size"]
        self.remaining_bytes -= size
        self.samples.append((size, max(seconds, 1e-9)))
        self.report()

    def report(self):
        total = len(self.plan)
        fraction = self.done / total if total else 1
        filled = int(fraction * 24)
        eta = None
        if self.done == total:
            eta = 0
        elif self.samples:
            size = sum(sample[0] for sample in self.samples)
            if size:
                eta = max(0, self.remaining_bytes) * sum(sample[1] for sample in self.samples) / size
        print(f"Progress [{'#' * filled}{'-' * (24 - filled)}] "
              f"{self.done}/{total} ({fraction:.1%}) | "
              f"Elapsed {_duration(time.perf_counter() - self.started)} | "
              f"File ETA {_duration(eta)}", flush=True)


def _clean_obs_value(v):
    if v is None or pd.isna(v):
        return None
    s = str(v).strip()
    if s == "" or s.lower() == "nan":
        return None
    return s


def get_obs_value_str(adata, row_i: int, candidates: list[str], default: str = "unknown") -> str:
    for key in candidates:
        if key and key in adata.obs.columns:
            v = _clean_obs_value(adata.obs[key].iloc[row_i])
            if v is not None:
                return v
    return default


def _normalize_var_key(profile: str, gid: str) -> str:
    if profile == "ensembl":
        return gene_mapping.normalize_ensembl_gene_id(gid)
    if profile == "soma_joinid":
        s = str(gid).strip()
        if s == "" or s.lower() == "nan":
            return ""
        return s
    return gene_mapping.normalize_gene_symbol(gid)


class BuildDataError(ValueError):
    def __init__(self, code, message, **details):
        super().__init__(f"{code}: {message}")
        self.code, self.details = code, details


UNKNOWN_DONORS = {"unknown", "nan", "none", "null", "na", "n/a", "not available", "not applicable"}


def choose_donor_column(adata, preferred_keys=()):
    # Respect the column actually used by the upstream SEACells run.
    declared = getattr(adata, "uns", {}).get("seacell_processing", {}).get("donor_column")
    if isinstance(declared, str) and declared in adata.obs:
        return declared
    candidates = list(dict.fromkeys(list(preferred_keys) + [
        "donor_id", "donor_ID", "DonorID", "pid", "donor", "Donor", "individual", "participant_id"]))
    fallback = None
    for key in candidates:
        if key not in adata.obs:
            continue
        if fallback is None:
            fallback = key
        values = adata.obs[key].map(_clean_obs_value)
        if any(v is not None and v.lower() not in UNKNOWN_DONORS for v in values):
            return key
    return fallback


def donor_value(adata, row, column):
    value = _clean_obs_value(adata.obs[column].iloc[row]) if column else None
    return value if value is not None and value.lower() not in UNKNOWN_DONORS else "unknown"


def expand_expression(adata, profile, mapping, n_columns, on_duplicate=None, duplicate_symbol_policy="exact"):
    """Resolve same-key duplicates exactly or by an explicitly requested row-wise maximum."""
    if duplicate_symbol_policy not in {"exact", "max"}:
        raise ValueError("duplicate_symbol_policy must be exact or max")
    keys = [_normalize_var_key(profile, gene).upper() for gene in adata.var.index.astype(str)]
    X = adata.X
    if isinstance(X, np.ndarray):
        get_col = lambda j: np.asarray(X[:, j]).ravel()
    else:
        X = X.tocsc()
        get_col = lambda j: np.asarray(X[:, j].toarray()).ravel()
    collision_columns = {}

    def raw_column(column, cache=False):
        if column in collision_columns:
            return collision_columns[column]
        values = get_col(column)
        if not np.isfinite(values).all() or (values < 0).any():
            raise BuildDataError("INVALID_EXPRESSION", "Mapped expression must be finite and nonnegative", input_column=column)
        if cache:
            collision_columns[column] = values
        return values

    owners, plan, compared, duplicates, merged_columns = {}, [], {}, {}, {}
    for col, key in enumerate(keys):
        targets = list(dict.fromkeys(mapping.get(key, []))) if key else []
        write_targets = []
        for target in targets:
            if target < 0 or target >= n_columns:
                raise BuildDataError("MAPPING_INDEX_INVALID", "Target outside output matrix", target=target)
            previous = owners.get(target)
            if previous is None:
                owners[target] = col
                write_targets.append(target)
                continue
            pair = previous, col
            if pair not in compared:
                original = raw_column(previous, cache=True)
                left, right = merged_columns.get(previous, original), raw_column(col, cache=True)
                compared[pair] = dict(identical=bool(np.array_equal(left, right)), left=left, right=right)
            comparison = compared[pair]
            identical = comparison["identical"]
            left, right = comparison["left"], comparison["right"]
            if keys[previous] != key or (not identical and duplicate_symbol_policy == "exact"):
                different = np.flatnonzero(left != right)
                sample = different[:10]
                raise BuildDataError("MAPPING_CONFLICT", "Input columns competing for a BMG column cannot be safely deduplicated",
                    target=target, input_columns=[previous, col],
                    input_genes=[str(adata.var.index[previous]), str(adata.var.index[col])],
                    normalized_input_keys=[keys[previous], key], values_identical=identical,
                    reason="different_normalized_keys" if keys[previous] != key else "different_expression_values",
                    n_different_cells=int(len(different)),
                    n_nonzero_cells=[int(np.count_nonzero(left)), int(np.count_nonzero(right))],
                    max_abs_difference=float(np.max(np.abs(left.astype(np.float64) - right.astype(np.float64)), initial=0)),
                    first_different_rows=sample.tolist(),
                    first_different_cell_ids=[str(adata.obs.index[i]) for i in sample],
                    first_values=[left[sample].tolist(), right[sample].tolist()])
            if pair not in duplicates and not identical:
                merged_columns[previous] = np.maximum(left, right)
            duplicates.setdefault(pair, []).append(target)
        if write_targets:
            plan.append((col, write_targets))
    for (previous, col), targets in duplicates.items():
        comparison = compared[(previous, col)]
        left, right, identical = comparison["left"], comparison["right"], comparison["identical"]
        event = dict(code="DUPLICATE_MAPPING_IDENTICAL_VALUES" if identical else "DUPLICATE_MAPPING_ELEMENTWISE_MAX",
            policy=duplicate_symbol_policy, input_columns=[previous, col],
            input_genes=[str(adata.var.index[previous]), str(adata.var.index[col])], normalized_input_key=keys[col],
            targets=targets, n_cells=int(adata.shape[0]), kept_input_column=previous if identical else None,
            output_owner_column=previous,
            n_different_cells=int(np.count_nonzero(left != right)),
            n_zero_to_nonzero_cells=int(np.count_nonzero((left == 0) & (right > 0))),
            n_multiple_nonzero_different_cells=int(np.count_nonzero((left > 0) & (right > 0) & (left != right))),
            n_output_values_increased=int(np.count_nonzero(right > left)),
            comparison="exact_before_float32")
        if on_duplicate is not None:
            on_duplicate(event)
        else:
            print("WARNING " + json.dumps(event, ensure_ascii=False), flush=True)
    expanded = np.zeros((adata.shape[0], n_columns), dtype=np.float32)
    nonzero = np.zeros(adata.shape[0], dtype=bool)
    for col, targets in plan:
        with np.errstate(over="ignore", invalid="ignore"):
            values = (merged_columns[col] if col in merged_columns else raw_column(col)).astype(np.float32, copy=False)
        if not np.isfinite(values).all():
            raise BuildDataError("INVALID_EXPRESSION", "Mapped expression exceeds float32 range", input_column=col)
        nonzero |= values != 0
        expanded[:, targets] = values[:, None]
    bad_rows = np.flatnonzero(~nonzero)
    if len(bad_rows):
        raise BuildDataError("ZERO_MAPPED_EXPRESSION", "Mapped cells have all-zero expression",
            n_zero_rows=len(bad_rows), matched_input_columns=len(plan), n_input_columns=len(keys),
            row_indices=bad_rows[:20].tolist(),
            cell_ids=[str(adata.obs.index[i]) for i in bad_rows[:20]])
    return expanded


def _signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _platform_signatures(config):
    signatures = {}
    for platform, spec in config["platforms"].items():
        identity = dict(mapping_profile=spec["mapping_profile"],
                        donor_obs_keys=spec.get("donor_obs_keys", []))
        if spec.get("var_reference"):
            identity["var_reference_sha256"] = sha256_file(spec["var_reference"])[0]
        signatures[platform] = _signature(identity)
    return signatures


def _load_manifest(output, schema):
    path = output / "dataset_manifest.json"
    if not path.exists():
        existing = [path for path in output.iterdir()
                    if path.name not in {"build_errors.jsonl", "dataset_manifest.json.tmp"}]
        if existing:
            raise BuildDataError("MANIFEST_MISSING", "Nonempty output has no manifest; choose a fresh output directory")
        manifest = dict(schema_version=1, feature_schema=schema, metadata=None,
                        imports=[], inputs={}, aliases={}, platforms={}, shards=[])
        atomic_json(path, manifest)
        return manifest
    manifest = read_json(path)
    if manifest.get("schema_version") != 1 or manifest.get("feature_schema") != schema:
        raise BuildDataError("FEATURE_SCHEMA_CHANGED", "Output schema/reference differs from this build")
    metadata = manifest["metadata"]
    if metadata:
        snapshot = output / metadata["parquet"]
        if sha256_file(snapshot)[0] != metadata["sha256"]:
            raise BuildDataError("METADATA_CHANGED", "Committed metadata snapshot checksum mismatch")
    for shard in manifest["shards"]:
        if not (output / shard["path"]).is_file():
            raise BuildDataError("SHARD_MISSING", "Committed matrix is missing", path=shard["path"])
    publish_aliases(output, metadata)
    return manifest


def _unchanged(entry, alias):
    return (alias is not None and entry["path"] == alias["path"]
            and all(entry[key] == alias[key] for key in ("size", "mtime_ns")))


def _record(adata, row, entry, batch_id, fingerprint, donor_column):
    record = {name: get_obs_value_str(adata, row, [name]) for name in COLUMN_ORDER[:15]}
    # Directory hierarchy is only a fallback for biological labels, never platform or mapping.
    parents = Path(entry["relative_path"]).parts[:-1]
    fallback = list(parents[-3:]) if len(parents) >= 3 else ["unknown"] * 3
    for name, default in zip(("tissue_general", "tissue", "disease"), fallback):
        record[name] = get_obs_value_str(adata, row, [name], default=default)
    record.update(source=entry["platform"], donor_id=donor_value(adata, row, donor_column),
                  import_batch_id=batch_id, input_file_id=fingerprint)
    record["assay"] = get_obs_value_str(adata, row, ["assay", "Assay"])
    record["batch"] = get_obs_value_str(adata, row, ["batch", "Batch", "SampleBatch", "processBatch", "Seqbatch"])
    return record


def _save_snapshots(output, frame, batch_id):
    directory = output / "metadata"
    directory.mkdir(exist_ok=True)
    paths = {}
    for extension in ("parquet", "csv"):
        path = directory / f"cell_metadata_{batch_id}.{extension}"
        temporary = path.with_name(path.name + ".tmp")
        if extension == "parquet":
            frame.to_parquet(temporary, index=False)
        else:
            frame.to_csv(temporary, index=False)
        os.replace(temporary, path)
        paths[extension] = path.relative_to(output).as_posix()
    paths.update(n_rows=len(frame), sha256=sha256_file(output / paths["parquet"])[0])
    return paths


def _publish(output, manifest, state, writer, state_path):
    records = writer.metadata()
    old = (pd.read_parquet(output / manifest["metadata"]["parquet"])
           if manifest["metadata"] else pd.DataFrame(columns=COLUMN_ORDER))
    fresh = pd.DataFrame(records, columns=COLUMN_ORDER)
    frame = pd.concat([old, fresh], ignore_index=True)
    frame["matrix_row_idx"] = frame["matrix_row_idx"].astype("int64")
    metadata = _save_snapshots(output, frame, state["batch_id"]) if records else manifest["metadata"]
    shards = [dict(path=part["matrix_file"], n_rows=len(part["records"]),
                   batch_id=state["batch_id"]) for part in writer.parts]
    receipt = dict(schema_version=1, batch_id=state["batch_id"],
                   duplicate_symbol_policy=state.get("duplicate_symbol_policy", "exact"),
                   created_utc=state["created_utc"], registry=state["config"],
                   feature_schema=state["feature_schema"],
                   files=[dict(state["plan"][int(index)], **result)
                          for index, result in state["files"].items()],
                   n_added_rows=len(records), shards=shards)
    receipt["statistics"] = dict(n_candidate_files=len(state["plan"]),
        n_imported_files=sum(not result["duplicate"] for result in state["files"].values()),
        n_duplicate_files=sum(result["duplicate"] for result in state["files"].values()),
        hash_seconds=sum(result["hash_seconds"] for result in state["files"].values()))
    receipt_path = f"imports/{state['batch_id']}.json"
    atomic_json(output / receipt_path, receipt)
    # Work on a separate object; manifest replacement is the single publication point.
    updated = json.loads(json.dumps(manifest))
    for index, result in state["files"].items():
        entry = state["plan"][int(index)]
        digest = result["sha256"]
        updated["aliases"][entry["alias_key"]] = dict(entry, sha256=digest)
        if not result["duplicate"]:
            updated["inputs"][digest] = dict(result, platform=entry["platform"],
                input_id=entry["input_id"], path=entry["path"], batch_id=state["batch_id"])
    updated["platforms"].update(state["platforms"])
    updated["shards"].extend(shards)
    updated["imports"].append(dict(batch_id=state["batch_id"], receipt=receipt_path,
                                    n_added_rows=len(records)))
    updated["metadata"] = metadata
    atomic_json(output / "dataset_manifest.json", updated)
    publish_aliases(output, metadata)
    state["published"] = True
    atomic_json(state_path, state)
    print(f"Published {state['batch_id']}: {len(records)} new rows, {len(shards)} new shards", flush=True)
    if (output / "cell_metadata_with_mappings.parquet").exists() and records:
        print("FIELD_MAPPING_STALE: regenerate enriched metadata before loading appended rows", flush=True)
    return updated


def _run(config, output, context, duplicate_symbol_policy="exact"):
    schema = dict(n_columns=config["n_columns"], dtype="float32",
                  feature_reference_sha256=sha256_file(config["feature_reference"])[0])
    manifest = _load_manifest(output, schema)
    platforms = _platform_signatures(config)
    for platform, signature in platforms.items():
        if platform in manifest["platforms"] and manifest["platforms"][platform] != signature:
            raise BuildDataError("PLATFORM_MAPPING_CHANGED", "Existing platform mapping configuration changed", platform=platform)
    state_path = output / ".build_state/active_import.json"
    state = read_json(state_path) if state_path.exists() else None
    if state and any(item["batch_id"] == state["batch_id"] for item in manifest["imports"]):
        # Recover a crash after manifest replacement, including compatibility alias repair.
        if not state.get("published"):
            state["published"] = True
            atomic_json(state_path, state)
    if not state or state.get("published"):
        discovered = scan_inputs(config)
        if not discovered and not manifest["inputs"]:
            raise BuildDataError("INPUT_FILES_EMPTY", "No H5AD files found in registered input roots")
        plan = [entry for entry in discovered
                if not _unchanged(entry, manifest["aliases"].get(entry["alias_key"]))]
        if not plan:
            print("No new or changed input files; dataset is up to date", flush=True)
            return manifest
        state = dict(batch_id=next_batch_id(output), config=config, feature_schema=schema,
                     platforms=platforms, plan=plan, files={}, complete=False, published=False,
                     created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        # Allocate the batch directory before storing the active pointer.
        (output / ".build_state" / state["batch_id"]).mkdir(parents=True)
        atomic_json(state_path, state)
    elif state["config"] != config:
        raise BuildDataError("ACTIVE_CONFIG_CHANGED", "Finish the active import with its original registry configuration")
    if state["platforms"] != platforms or state["feature_schema"] != schema:
        raise BuildDataError("ACTIVE_REFERENCE_CHANGED", "Active import references have changed")
    # Per-file receipts avoid rewriting the entire input plan after every fingerprint/read.
    batch_directory = output / ".build_state" / state["batch_id"]
    for result_path in batch_directory.glob("file-*.json"):
        index = str(int(result_path.stem.split("-")[1]))
        state["files"][index] = read_json(result_path)
    writer = PartWriter(output, state, config["n_columns"], config["max_cells_per_part"])
    if duplicate_symbol_policy == "exact":
        for index, result in state["files"].items():
            contributes = (int(index) < writer.cursor["file_index"] or
                          (int(index) == writer.cursor["file_index"] and writer.cursor["row"] > 0))
            if contributes and any(event.get("code") == "DUPLICATE_MAPPING_ELEMENTWISE_MAX"
                                   for event in result.get("duplicate_mappings", [])):
                raise BuildDataError("DUPLICATE_POLICY_CHANGED", "Committed rows use max; resume with --duplicate-symbol-policy max")
    if state.get("duplicate_symbol_policy") != duplicate_symbol_policy:
        state["duplicate_symbol_policy"] = duplicate_symbol_policy
        atomic_json(state_path, state)
    print(f"Import {state['batch_id']}: {len(state['plan'])} candidate files, "
          f"{len(writer.parts)} committed shards", flush=True)
    if state["complete"]:
        print("File processing complete; publishing metadata and manifest", flush=True)
        return _publish(output, manifest, state, writer, state_path)
    # Validate all contributing files before accepting any checkpoint from an interrupted batch.
    for index, result in state["files"].items():
        index = int(index)
        if index < writer.cursor["file_index"] or (index == writer.cursor["file_index"] and writer.cursor["row"]):
            entry = state["plan"][index]
            if file_stamp(entry["path"]) != {key: entry[key] for key in ("size", "mtime_ns")}:
                raise BuildDataError("COMMITTED_INPUT_CHANGED", "An input contributing committed rows has changed", path=entry["path"])
    mappings = {}
    start_index, start_row = writer.cursor["file_index"], writer.cursor["row"]
    progress = FileProgress(state["plan"], initial=start_index)
    known = set(manifest["inputs"])
    known.update(result["sha256"] for i, result in state["files"].items()
                 if int(i) < start_index and not result["duplicate"])
    for index in range(start_index, len(state["plan"])):
        file_started = time.perf_counter()
        entry = state["plan"][index]
        context.update(platform=entry["platform"], file=entry["path"], batch_id=state["batch_id"])
        path = Path(entry["path"])
        print(f"Starting [{index + 1}/{len(state['plan'])}] {path}", flush=True)
        stamp = file_stamp(path)
        expected = {key: entry[key] for key in ("size", "mtime_ns")}
        if stamp != expected:
            raise BuildDataError("INPUT_CHANGED", "Input changed after batch discovery; restore the original input", path=str(path))
        result = state["files"].get(str(index))
        if result is None:
            digest, seconds = sha256_file(path)
            if file_stamp(path) != stamp:
                raise BuildDataError("INPUT_CHANGED_DURING_HASH", "Input changed while hashing")
            alias = manifest["aliases"].get(entry["alias_key"])
            if alias and alias["sha256"] != digest:
                raise BuildDataError("IMPORTED_INPUT_CHANGED", "Previously imported input content changed; use a fresh output directory")
            result = dict(sha256=digest, hash_seconds=seconds, duplicate=digest in known,
                          size=stamp["size"], n_rows=0)
            state["files"][str(index)] = result
            atomic_json(batch_directory / f"file-{index:06d}.json", result)
        if result["duplicate"]:
            print(f"DUPLICATE_INPUT: {path} ({result['sha256']})", flush=True)
            progress.complete(index, time.perf_counter() - file_started)
            continue
        known.add(result["sha256"])
        print(f"Processing [{index + 1}/{len(state['plan'])}] {path}", flush=True)
        adata = ad.read_h5ad(path)
        if adata.shape[0] == 0:
            raise BuildDataError("EMPTY_INPUT", "Input contains no metacells")
        platform = entry["platform"]
        if platform not in mappings:
            mappings[platform] = gene_mapping.mapping_for_profile(entry["mapping_profile"],
                config["feature_reference"], config["n_columns"], entry.get("var_reference"))
        duplicate_events = []
        def record_duplicate(event):
            duplicate_events.append(event)
            warning = dict(**context, time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **event)
            with (output / "build_warnings.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(warning, ensure_ascii=False, allow_nan=False) + "\n")
            print("WARNING " + json.dumps(warning, ensure_ascii=False), flush=True)
        expanded = expand_expression(adata, entry["mapping_profile"], mappings[platform], config["n_columns"],
                                     on_duplicate=record_duplicate, duplicate_symbol_policy=duplicate_symbol_policy)
        if file_stamp(path) != stamp:
            raise BuildDataError("INPUT_CHANGED_DURING_READ", "Input changed while being processed")
        result["n_rows"] = len(expanded)
        result["duplicate_mappings"] = duplicate_events
        atomic_json(batch_directory / f"file-{index:06d}.json", result)
        donor_column = choose_donor_column(adata, entry["donor_obs_keys"])
        first = start_row if index == start_index else 0
        if first >= len(expanded):
            raise BuildDataError("CHECKPOINT_INVALID", "Resume row is outside the input")
        for row in range(first, len(expanded)):
            record = _record(adata, row, entry, state["batch_id"], result["sha256"], donor_column)
            cursor = (dict(file_index=index + 1, row=0) if row + 1 == len(expanded)
                      else dict(file_index=index, row=row + 1))
            writer.append((platform, record["tissue_general"]), expanded[row], record, cursor)
        # File boundaries are commit boundaries; no old partial shard is ever reopened.
        writer.flush()
        del expanded, adata
        progress.complete(index, time.perf_counter() - file_started)
    state["complete"] = True
    atomic_json(state_path, state)
    print("File processing complete; publishing metadata and manifest", flush=True)
    return _publish(output, manifest, state, writer, state_path)


def build_dataset(registry_path, duplicate_symbol_policy="exact"):
    if duplicate_symbol_policy not in {"exact", "max"}:
        raise ValueError("duplicate_symbol_policy must be exact or max")
    config = load_registry(registry_path)
    gene_mapping.load_bmg_feature_list.cache_clear()
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    context = dict(platform=None, file=None, batch_id=None)
    try:
        return _run(config, output, context, duplicate_symbol_policy)
    except Exception as exc:
        error = dict(**context, time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                     code=getattr(exc, "code", type(exc).__name__), message=str(exc),
                     details=getattr(exc, "details", {}), traceback=traceback.format_exc())
        with (output / "build_errors.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(error, ensure_ascii=False) + "\n")
        print(f"BUILD_STOPPED: {error['code']}: {exc}", flush=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=Path(__file__).with_name("input_registry.json"))
    parser.add_argument("--duplicate-symbol-policy", choices=("exact", "max"), default="exact",
                        help="Same normalized gene key only: require equal vectors or select each metacell's maximum")
    args = parser.parse_args()
    build_dataset(args.registry, duplicate_symbol_policy=args.duplicate_symbol_policy)


if __name__ == "__main__":
    main()
