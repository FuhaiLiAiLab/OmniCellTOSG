"""Explicit input configuration and streaming file fingerprints."""
import hashlib
import json
import re
from pathlib import Path
import time

PROFILES = {"gene_symbol", "soma_joinid", "ensembl"}


def sha256_file(path, chunk_size=8 * 1024 * 1024):
    started = time.perf_counter()
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest(), time.perf_counter() - started


def file_stamp(path):
    info = Path(path).stat()
    return dict(size=info.st_size, mtime_ns=info.st_mtime_ns)


def load_registry(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported input registry schema_version")
    base = path.parent
    def resolve(value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Configured paths must be nonempty strings")
        return str((base / value).resolve())
    config["output_dir"] = resolve(config["output_dir"])
    config["feature_reference"] = resolve(config["feature_reference"])
    config.setdefault("n_columns", 412039)
    config.setdefault("max_cells_per_part", 10000)
    if (type(config["n_columns"]) is not int or config["n_columns"] < 1
            or type(config["max_cells_per_part"]) is not int or config["max_cells_per_part"] < 1):
        raise ValueError("Column and part sizes must be positive integers")
    if not isinstance(config.get("platforms"), dict) or not config["platforms"]:
        raise ValueError("platforms must be a nonempty object")
    for platform, spec in config["platforms"].items():
        if platform != platform.strip() or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _-]*", platform):
            raise ValueError("Platform names must contain only letters, digits, spaces, underscores or hyphens")
        if spec.get("mapping_profile") not in PROFILES:
            raise ValueError(f"Explicit mapping_profile required for {platform}")
        donor_keys = spec.get("donor_obs_keys", [])
        if not isinstance(donor_keys, list) or any(not isinstance(key, str) or not key for key in donor_keys):
            raise ValueError(f"donor_obs_keys must be a list of column names for {platform}")
        if spec["mapping_profile"] == "soma_joinid":
            spec["var_reference"] = resolve(spec["var_reference"])
        if not isinstance(spec.get("inputs"), list) or not spec["inputs"]:
            raise ValueError(f"At least one input required for {platform}")
        ids = set()
        for entry in spec["inputs"]:
            input_id = entry["input_id"]
            if not isinstance(input_id, str) or not input_id or input_id in ids:
                raise ValueError(f"Unique input_id values required within {platform}")
            ids.add(input_id)
            entry["path"] = resolve(entry["path"])
    return config


def scan_inputs(config):
    """List/stat files only. Unchanged imported files do not get hashed again."""
    found = []
    output = Path(config["output_dir"])
    for platform, spec in config["platforms"].items():
        for entry in spec["inputs"]:
            root = Path(entry["path"])
            if not root.is_dir():
                raise FileNotFoundError(f"Input root does not exist: {root}")
            if root == output or root in output.parents:
                raise ValueError("Output directory must not be inside an input root")
            for path in sorted(root.rglob("*.h5ad")):
                if not path.is_file():
                    continue
                relative = path.relative_to(root).as_posix()
                alias_key = json.dumps([platform, entry["input_id"], relative], separators=(",", ":"))
                found.append(dict(alias_key=alias_key, platform=platform, input_id=entry["input_id"],
                    relative_path=relative, path=str(path), mapping_profile=spec["mapping_profile"],
                    donor_obs_keys=spec.get("donor_obs_keys", []),
                    var_reference=spec.get("var_reference"), **file_stamp(path)))
    return found
