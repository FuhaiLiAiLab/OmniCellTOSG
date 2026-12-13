"""Donor-isolated SEACells. Scientific dependencies are loaded on demand."""
import argparse
import csv
import hashlib
import json
import logging
import os
import re
from pathlib import Path
import sys
import time
import uuid
from contextlib import contextmanager

VERSION = "donor-counts-optimized"
UNKNOWN = {"", "unknown", "nan", "none", "null", "na", "n/a", "not available", "not applicable"}
DEFAULT_OBS = ["dataset_id", "cell_type", "development_stage", "disease", "sex",
               "suspension_type", "tissue", "tissue_general"]


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    for attempt in range(10):
        try:
            os.replace(tmp, path)
            break
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.025)


def read_json(path):
    for attempt in range(10):
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except PermissionError:
            # Windows replacement/read sharing can transiently deny access.
            if attempt == 9:
                raise
            time.sleep(0.025)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def normalize_donor(value, unknown=UNKNOWN):
    import pandas as pd
    if pd.isna(value):
        return "unknown"
    value = str(value).strip()
    return "unknown" if value.lower() in unknown else value


def select_donor(obs, keys, unknown=UNKNOWN):
    fallback = None
    for key in keys:
        if key not in obs:
            continue
        values = obs[key].map(lambda v: normalize_donor(v, unknown)).astype(str)
        if fallback is None:
            fallback = (key, values)
        if (values != "unknown").any():
            return key, values
    if fallback is None:
        raise ValueError("DONOR_COLUMN_NOT_FOUND: " + str(keys))
    return fallback


def validate_counts(matrix, chunk=1_000_000, tol=1e-6):
    import numpy as np
    import scipy.sparse as sp
    if len(matrix.shape) != 2 or min(matrix.shape) == 0:
        return False, "empty matrix"
    if matrix.dtype.kind not in "iuf":
        return False, "not real numeric"
    values = matrix.data if sp.issparse(matrix) else np.asarray(matrix).reshape(-1)
    positive = False
    for start in range(0, values.size, chunk):
        block = values[start:start + chunk]
        if not np.isfinite(block).all():
            return False, "NaN or Inf"
        if (block < 0).any():
            return False, "negative values"
        if matrix.dtype.kind == "f" and (np.abs(block - np.rint(block)) > tol).any():
            return False, "noninteger values"
        positive |= bool((block > 0).any())
    return (True, "integer-like") if positive else (False, "all zero")


def same_counts(left, right):
    import numpy as np
    import scipy.sparse as sp
    lm, ln = left
    rm, rn = right
    if lm.shape != rm.shape:
        return False
    order = rn.get_indexer(ln)
    if (order < 0).any():
        return False
    # Bound dense temporary storage as well as sparse comparison work.
    chunk = max(1, min(256, 1_000_000 // max(1, lm.shape[1])))
    for start in range(0, lm.shape[0], chunk):
        a = sp.csr_matrix(lm[start:start + chunk], dtype=np.float64)
        b = sp.csr_matrix(rm[start:start + chunk], dtype=np.float64)[:, order]
        diff = a - b
        if diff.nnz and np.max(np.abs(diff.data)) > 1e-6:
            return False
    return True


def choose_counts(ad):
    candidates = []
    if "counts" in ad.layers:
        candidates.append(("layer:counts", ad.layers["counts"], ad.var))
    candidates.append(("X", ad.X, ad.var))
    if ad.raw is not None:
        candidates.append(("raw", ad.raw.X, ad.raw.var))
    if "raw" in ad.layers:
        candidates.append(("layer:raw", ad.layers["raw"], ad.var))
    checks, good = [], []
    for name, matrix, var in candidates:
        valid, reason = validate_counts(matrix)
        if not var.index.is_unique:
            valid, reason = False, "duplicate gene names"
        checks.append(dict(source=name, valid=valid, reason=reason, n_genes=matrix.shape[1]))
        if valid:
            good.append((name, matrix, var))
    if not good:
        return None, checks, "COUNTS_NOT_FOUND"
    first = good[0]
    for other in good[1:]:
        if not same_counts((first[1], first[2].index), (other[1], other[2].index)):
            return None, checks, "COUNTS_AMBIGUOUS"
    return first, checks, None


@contextmanager
def measure(totals, key, group=None):
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        totals[key] = totals.get(key, 0.0) + elapsed
        if group is not None:
            group[key] = group.get(key, 0.0) + elapsed


def group_positions(codes, n_groups):
    """Stable cell positions for all groups, computed once and shared by obs/QC."""
    import numpy as np
    codes = np.asarray(codes)
    if codes.ndim != 1 or codes.dtype.kind not in "iu" or (codes < 0).any() or (codes >= n_groups).any():
        raise ValueError("ASSIGNMENT_CHECK_FAILED: invalid group codes")
    order = np.argsort(codes, kind="stable")
    return np.split(order, np.cumsum(np.bincount(codes, minlength=n_groups))[:-1])


def aggregate_codes(counts, codes, n_groups, expected_totals=None):
    import numpy as np
    import scipy.sparse as sp
    codes = np.asarray(codes)
    if (codes.ndim != 1 or len(codes) != counts.shape[0] or codes.dtype.kind not in "iu"
            or n_groups < 1 or (codes < 0).any() or (codes >= n_groups).any()):
        raise ValueError("ASSIGNMENT_CHECK_FAILED: invalid assignments")
    if (np.bincount(codes, minlength=n_groups) == 0).any():
        raise ValueError("ASSIGNMENT_CHECK_FAILED: empty groups")
    counts = sp.csr_matrix(counts, dtype=np.float64)
    membership = sp.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))),
                               shape=(n_groups, len(codes)))
    summed = (membership @ counts).tocsr()
    if expected_totals is None:
        expected_totals = np.asarray(counts.sum(axis=0)).ravel()
    if not np.allclose(np.asarray(summed.sum(axis=0)).ravel(), expected_totals, rtol=1e-12, atol=1e-6):
        raise ValueError("COUNTS_SUM_MISMATCH")
    return summed


def aggregate_counts(counts, labels):
    import numpy as np
    import pandas as pd
    codes, names = pd.factorize(np.asarray(labels, dtype=object), sort=False)
    summed = aggregate_codes(counts, codes, len(names))
    return summed, codes, names


def write_assignment_cache(path, info_path, fingerprint, rows, codes, fit_info):
    """Persist assignments only; token couples the archive to its commit record."""
    import numpy as np
    path = Path(path)
    token = uuid.uuid4().hex
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as f:
            # No compression CPU overhead, and no counts/obs/var copies on disk.
            np.savez(f, rows=np.asarray(rows, dtype=np.int64), codes=np.asarray(codes, dtype=np.int32),
                     token=np.asarray(token), fingerprint=np.asarray(fingerprint))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        atomic_json(info_path, dict(token=token, fingerprint=fingerprint, fit=fit_info))
    finally:
        tmp.unlink(missing_ok=True)


def read_assignment_cache(path, info_path, fingerprint, expected_rows):
    import numpy as np
    info = read_json(info_path)
    with np.load(path, allow_pickle=False) as data:
        if (info["fingerprint"] != fingerprint or str(data["fingerprint"].item()) != fingerprint
                or str(data["token"].item()) != info["token"]
                or not np.array_equal(data["rows"], expected_rows)):
            raise ValueError("Checkpoint input/commit mismatch")
        codes = data["codes"].copy()
    n_requested = info["fit"]["n_requested"]
    if (codes.ndim != 1 or len(codes) != len(expected_rows) or codes.dtype.kind not in "iu"
            or not len(codes) or (codes < 0).any() or (codes >= n_requested).any()):
        raise ValueError("Invalid checkpoint assignments")
    if not np.array_equal(np.unique(codes), np.arange(int(codes.max()) + 1)):
        raise ValueError("Noncontiguous checkpoint assignments")
    return codes, info["fit"]


def stack_groups(groups, gene_names):
    """Direct stacking is valid only when all groups use identical gene order."""
    import pandas as pd
    import scipy.sparse as sp
    columns = groups[0][1].columns
    for matrix, obs, genes in groups:
        if not genes.equals(gene_names) or matrix.shape != (len(obs), len(gene_names)):
            raise ValueError("ASSIGNMENT_CHECK_FAILED: gene order/shape mismatch")
        if not obs.columns.equals(columns):
            raise ValueError("ASSIGNMENT_CHECK_FAILED: obs columns mismatch")
    matrix = sp.vstack([g[0] for g in groups], format="csr")
    obs = pd.concat([g[1] for g in groups], axis=0)
    if not obs.index.is_unique:
        raise ValueError("ASSIGNMENT_CHECK_FAILED: duplicate metacell IDs")
    return matrix, obs


def atomic_h5ad(ad, path):
    path = Path(path)
    tmp = path.with_name(path.stem + f".{os.getpid()}.tmp.h5ad")
    ad.write_h5ad(tmp)
    os.replace(tmp, path)


def clean_obs(obs):
    import pandas as pd
    for col in obs:
        if obs[col].dtype == object or isinstance(obs[col].dtype, pd.CategoricalDtype):
            obs[col] = obs[col].map(lambda v: "" if pd.isna(v) else str(v)).astype(str)
    return obs


def cleanup_assignment_cache(directory):
    """Remove only assignment archives and numbered commit records, nonrecursively."""
    directory = Path(directory)
    if directory.is_symlink():
        raise OSError("Refusing to clean a symlinked cache directory")
    deleted, freed, errors = 0, 0, []
    for path in directory.iterdir():
        if not re.fullmatch(r"\d+(?:\.assignments\.npz|\.json)", path.name):
            continue
        try:
            size = path.lstat().st_size
            path.unlink()  # never follows symlinks or removes nested directories
            deleted += 1
            freed += size
        except FileNotFoundError:
            continue
        except OSError as exc:
            errors.append(dict(file=path.name, message=repr(exc)))
    return dict(status="failed" if errors else "removed", deleted_files=deleted,
                freed_bytes=freed, errors=errors)


def process(args):
    import anndata as an
    import numpy as np
    import pandas as pd
    import scanpy as sc
    import scipy.sparse as sp
    from SEACells.cpu import SEACellsCPU

    rel = Path(args.file)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError("--file must be relative to --in_dir without '..'")
    source = Path(args.in_dir) / rel
    reports = Path(args.out_dir) / "reports" / rel.parent / rel.stem
    reports.mkdir(parents=True, exist_ok=True)
    output = Path(args.out_dir) / "meta_cells" / rel.parent / (rel.stem + "_SEACells.h5ad")
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    result = dict(version=VERSION, file=rel.as_posix(), status="FAILED", events=[], groups=[],
                  n_metacells=0, n_cells_input=0, n_cells_used=0, n_cells_unknown=0,
                  n_cells_skipped=0, n_cells_failed=0, retryable=False, output_file=None)
    timings = result["timings_seconds"] = {}
    caches = None

    def event(code, message, donor=None, severity="WARNING", n_cells=None):
        item = dict(code=code, message=str(message), donor_id=donor, severity=severity,
                    n_cells=n_cells, time=time.time())
        result["events"].append(item)
        logging.log(logging.ERROR if severity == "ERROR" else logging.WARNING, "%s: %s", code, message)
        with (reports / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    def finish():
        if result["status"] == "FAILED":
            result["n_cells_failed"] = result["n_cells_input"] - result["n_cells_used"] - result["n_cells_skipped"]
        result.update(elapsed_seconds=time.time() - started, finished_at=time.time())
        if result["groups"]:
            group_rows = [{**{k: v for k, v in g.items() if k != "timings_seconds"},
                           **{"timing_" + k + "_seconds": v for k, v in g.get("timings_seconds", {}).items()}}
                          for g in result["groups"]]
            with (reports / "groups.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=sorted(set().union(*(g.keys() for g in group_rows))))
                writer.writeheader()
                writer.writerows(group_rows)
        eligible = (caches is not None and result["status"] in {"SUCCESS", "PARTIAL_SUCCESS"}
                    and result["n_cells_failed"] == 0 and not result["retryable"]
                    and result["output_file"] is not None and output.is_file())
        keep_cache = getattr(args, "keep_assignment_cache", False)
        result["cache_cleanup"] = dict(status="pending" if eligible and not keep_cache else "retained",
            reason="explicit_keep" if keep_cache else "output_not_final" if not eligible else "completed_file")

        def persist_result():
            atomic_json(reports / "result.json", result)
            if args.result_json and Path(args.result_json).resolve() != (reports / "result.json").resolve():
                atomic_json(args.result_json, result)

        # Final h5ad and BOTH result records must be committed before removing recovery data.
        persist_result()
        if eligible and not keep_cache:
            try:
                with measure(timings, "cache_cleanup"):
                    result["cache_cleanup"] = cleanup_assignment_cache(caches)
            except OSError as exc:
                result["cache_cleanup"] = dict(status="failed", message=repr(exc))
            if result["cache_cleanup"]["status"] == "failed":
                warning = dict(code="CACHE_CLEANUP_FAILED", severity="WARNING", donor_id=None,
                    message=str(result["cache_cleanup"]), n_cells=None, time=time.time())
                result["events"].append(warning)
                logging.warning("CACHE_CLEANUP_FAILED: %s", warning["message"])
                try:
                    with (reports / "events.jsonl").open("a", encoding="utf-8") as f:
                        f.write(json.dumps(warning) + "\n")
                except OSError:
                    logging.exception("Unable to append cache cleanup warning")
            else:
                logging.info("CACHE_CLEANUP_DONE %s", result["cache_cleanup"])
            # Housekeeping/reporting errors must not invalidate an already committed output.
            result.update(elapsed_seconds=time.time() - started, finished_at=time.time())
            try:
                persist_result()
            except OSError:
                logging.exception("Unable to update cleanup result; original completion records remain valid")
        print(f"N_METACELLS={result['n_metacells']}\nFILE_STATUS={result['status']}", flush=True)
        return result

    try:
        stat = source.stat()
        config = {k: v for k, v in vars(args).items()
                  if k not in {"result_json", "out_dir", "keep_assignment_cache"}}
        fingerprint = digest([VERSION, digest(Path(__file__).read_text(encoding="utf-8")),
                              str(source.resolve()), stat.st_size, stat.st_mtime_ns, config])
        result["fingerprint"] = fingerprint
        with measure(timings, "read_input"):
            ad = sc.read_h5ad(source)
        result["n_cells_input"] = ad.n_obs
        if args.target_obs not in ad.obs:
            event("TARGET_OBS_MISSING", f"{args.target_obs} absent; purity report omitted")
        if not ad.n_obs or not ad.n_vars:
            event("EMPTY_INPUT", "No cells or genes")
            result["status"] = "SKIPPED"
            return finish()
        if not ad.var_names.is_unique or (ad.raw is not None and not ad.raw.var_names.is_unique):
            event("DUPLICATE_GENE_NAMES", "Gene identifiers must be unique", severity="ERROR")
            result["n_cells_failed"] = ad.n_obs
            return finish()
        if not ad.obs_names.is_unique:
            event("DUPLICATE_CELL_NAMES", "Made internal names unique; preserved original row indices")
            ad.obs_names_make_unique()
        donor_col, donors = select_donor(ad.obs, args.donor_obs_keys,
                                         UNKNOWN | {s.strip().lower() for s in args.unknown_values})
        ad.obs[donor_col] = donors.to_numpy()
        result.update(donor_column=donor_col, n_cells_unknown=int((donors == "unknown").sum()))
        if result["n_cells_unknown"]:
            event("UNKNOWN_DONOR_PRESENT", "Modeled within this file only; may mix real individuals",
                  "unknown", n_cells=result["n_cells_unknown"])
        with measure(timings, "counts_validation"):
            selected, checks, error = choose_counts(ad)
        result["counts_checks"] = checks
        if error:
            event(error, "No unambiguous counts source; see counts_checks", severity="ERROR")
            result["n_cells_failed"] = ad.n_obs
            return finish()
        counts_source, full_counts, var = selected
        full_counts = sp.csr_matrix(full_counts, dtype=np.float64)
        var = var.copy()
        # Modeling only needs obs from the original object now. Drop unused X,
        # raw and layers before allocating donor kernels (often the largest cost).
        ad = an.AnnData(obs=ad.obs.copy())
        del selected
        result["counts_source"] = counts_source
        keep = list(ad.obs.columns) if args.keep_all_obs == "True" else [c for c in DEFAULT_OBS if c in ad.obs]
        keep = [c for c in dict.fromkeys([donor_col] + keep)
                if c not in {"SEACell", "n_raw_cells", "raw_file", "raw_file_indices"}]
        caches = reports / "groups" / fingerprint
        caches.mkdir(parents=True, exist_ok=True)
        outputs = []
        used = np.zeros(full_counts.shape[0], dtype=bool)
        expected_gene_totals = np.zeros(full_counts.shape[1], dtype=np.float64)
        with measure(timings, "donor_preparation"):
            # One full-file row reduction. No donor matrix copy just to find zeros.
            zero_library = np.asarray(full_counts.sum(axis=1)).ravel() == 0
            donor_codes, donor_names = pd.factorize(donors.to_numpy(), sort=False)
            donor_positions = group_positions(donor_codes, len(donor_names))
        file_id = digest([args.input_namespace, str(source.resolve())])[:16]
        for number, (donor, rows) in enumerate(zip(donor_names, donor_positions)):
            zero = zero_library[rows]
            if zero.any():
                event("ZERO_COUNT_CELLS", "Excluded zero-library cells before modeling", donor, n_cells=int(zero.sum()))
                result["n_cells_skipped"] += int(zero.sum())
                rows = rows[~zero]
            n = len(rows)
            group = dict(donor_id=donor, n_cells=n, status="FAILED", n_metacells=0)
            result["groups"].append(group)
            logging.info("DONOR_START donor=%s cells=%d", donor, n)
            if n < args.min_donor_cells:
                group.update(status="SKIPPED", reason="DONOR_TOO_SMALL")
                result["n_cells_skipped"] += n
                event("DONOR_TOO_SMALL", f"{n} < {args.min_donor_cells}", donor, n_cells=n)
                continue
            cache = caches / f"{number}.assignments.npz"
            info = caches / f"{number}.json"
            begin, stage = time.time(), "preprocess"
            group_timings = group["timings_seconds"] = {}
            model = model_ad = counts = weights = stored = None
            try:
                k = min(n - 1, max(args.min_metacells, int(np.floor(n / args.cells_per_metacell + 0.5))))
                group["n_requested"] = k
                codes, fit_info = None, None
                if cache.exists() and info.exists():
                    try:
                        with measure(timings, "checkpoint_read", group_timings):
                            codes, fit_info = read_assignment_cache(cache, info, fingerprint, rows)
                            if fit_info["n_requested"] != k:
                                raise ValueError("Checkpoint metacell request mismatch")
                        logging.info("DONOR_RESUME donor=%s", donor)
                    except Exception as exc:
                        codes = fit_info = None
                        event("ASSIGNMENT_CACHE_INVALID", f"Recomputing donor: {exc!r}", donor)
                resumed = codes is not None
                group["resumed"] = resumed
                with measure(timings, "donor_slice", group_timings):
                    counts = full_counts[rows]  # exactly one counts row slice per donor
                    donor_obs = ad.obs.iloc[rows]
                if not resumed:
                    with measure(timings, "preprocessing", group_timings):
                        expressed = np.asarray((counts > 0).sum(axis=0)).ravel() > 0
                        if expressed.sum() < 4:
                            raise ValueError("INSUFFICIENT_FEATURES: fewer than four expressed genes")
                        # Sparse column slicing already owns its data; no second .copy().
                        model_ad = an.AnnData(counts[:, expressed], obs=donor_obs[[]].copy(),
                                              var=var.loc[expressed].copy())
                        sc.pp.normalize_total(model_ad, target_sum=1e4)
                        sc.pp.log1p(model_ad)
                        sc.pp.highly_variable_genes(model_ad, n_top_genes=min(1500, model_ad.n_vars))
                        n_pcs = min(50, n - 1, int(model_ad.var.highly_variable.sum()) - 1)
                        if n_pcs < 2:
                            raise ValueError("INSUFFICIENT_FEATURES: too few variable genes")
                        seed = (args.seed + number) % (2 ** 32 - 1)
                        np.random.seed(seed)
                        sc.tl.pca(model_ad, n_comps=n_pcs, use_highly_variable=True, random_state=seed)
                        if not np.isfinite(model_ad.obsm["X_pca"]).all() or np.var(model_ad.obsm["X_pca"]) == 0:
                            raise ValueError("INSUFFICIENT_FEATURES: invalid or constant PCA")
                    stage = "fit"
                    # Palantir removes the first eigenvector before sampling.
                    # Older samplers allocate floor(k / n_components) columns;
                    # requesting more components than waypoints yields zero columns.
                    waypoint_eigs = min(10, n_pcs, n - 2, k + 1)
                    group["n_waypoint_eigs"] = waypoint_eigs
                    model = SEACellsCPU(model_ad, build_kernel_on="X_pca", n_SEACells=k,
                        n_waypoint_eigs=waypoint_eigs, n_neighbors=min(15, n - 2),
                        convergence_epsilon=args.convergence_epsilon)
                    with measure(timings, "kernel", group_timings):
                        model.construct_kernel_matrix()
                    with measure(timings, "initialization", group_timings):
                        model.initialize_archetypes()
                    fit_warnings = []
                    with measure(timings, "fit", group_timings):
                        try:
                            model.fit(min_iter=args.min_iter, max_iter=args.max_iter)
                        except RuntimeWarning as exc:
                            if "not converged" not in str(exc).lower() or getattr(model, "A_", None) is None:
                                raise
                            group["converged"] = False
                            event("MAX_ITER_REACHED", str(exc), donor, n_cells=n)
                            fit_warnings.append(result["events"][-1])
                        else:
                            group["converged"] = True
                    stage = "validate"
                    with measure(timings, "assignments", group_timings):
                        weights = model.A_
                        stored = weights.data if sp.issparse(weights) else np.asarray(weights)
                        if weights.shape != (k, n) or not np.isfinite(stored).all() or (stored < -1e-8).any():
                            raise ValueError("ASSIGNMENT_CHECK_FAILED: invalid soft weights")
                        if not np.allclose(np.asarray(weights.sum(axis=0)), 1, atol=1e-4):
                            raise ValueError("ASSIGNMENT_CHECK_FAILED: assignment weights do not sum to one")
                        labels = model.get_hard_assignments()["SEACell"].reindex(model_ad.obs_names)
                        codes, names = pd.factorize(labels.to_numpy(), sort=False)
                        if (codes < 0).any() or len(codes) != n:
                            raise ValueError("ASSIGNMENT_CHECK_FAILED: missing labels")
                    fit_info = dict(n_requested=k, converged=group["converged"], warnings=fit_warnings)
                else:
                    group["converged"] = fit_info["converged"]
                    result["events"].extend(fit_info.get("warnings", []))
                stage = "validate"
                n_meta = int(codes.max()) + 1
                with measure(timings, "aggregation", group_timings):
                    raw_totals = np.asarray(counts.sum(axis=0)).ravel()
                    summed = aggregate_codes(counts, codes, n_meta, expected_totals=raw_totals)
                with measure(timings, "metadata", group_timings):
                    positions = group_positions(codes, n_meta)
                    sizes = np.asarray([len(p) for p in positions])
                    meta_obs = pd.DataFrame(index=[f"{file_id}:d{number}:m{i}" for i in range(n_meta)])
                    meta_obs["n_raw_cells"] = sizes
                    meta_obs["raw_file"] = rel.as_posix()
                    meta_obs["raw_file_indices"] = [",".join(map(str, rows[p])) for p in positions]
                    for col in keep:
                        values = donor_obs[col]
                        if col == donor_col:
                            meta_obs[col] = donor
                        elif col == "sex" and donor != "unknown" and values.dropna().nunique() > 1:
                            meta_obs[col] = ""
                            event("METADATA_CONFLICT", "Conflicting sex within donor; left blank", donor)
                        else:
                            modes = [values.iloc[p].mode(dropna=True) for p in positions]
                            meta_obs[col] = [m.iloc[0] if len(m) else np.nan for m in modes]
                    if args.target_obs in donor_obs:
                        annotations = donor_obs[args.target_obs]
                        purity, coverage = [], []
                        for p in positions:
                            subset = annotations.iloc[p]
                            known = subset.dropna()
                            purity.append(float(known.value_counts().max() / len(known)) if len(known) else None)
                            coverage.append(float(len(known) / len(subset)))
                        atomic_json(caches / f"{number}.purity.json", dict(metacell_ids=meta_obs.index.tolist(),
                                    purity=purity, annotation_coverage=coverage))
                        valid = [p for p in purity if p is not None]
                        group["mean_purity"] = float(np.mean(valid)) if valid else None
                    if donor_obs[donor_col].nunique() != 1 or sizes.sum() != n or used[rows].any():
                        raise ValueError("ASSIGNMENT_CHECK_FAILED")
                    meta_obs = clean_obs(meta_obs)
                if not resumed:
                    with measure(timings, "checkpoint_write", group_timings):
                        write_assignment_cache(cache, info, fingerprint, rows, codes, fit_info)
                group.update(status="SUCCESS", n_metacells=n_meta, min_size=int(sizes.min()),
                    median_size=float(np.median(sizes)), max_size=int(sizes.max()),
                    elapsed_seconds=time.time() - begin)
                outputs.append((summed, meta_obs, var.index))
                expected_gene_totals += raw_totals
                used[rows] = True
                result["n_cells_used"] += n
                logging.info("DONOR_DONE donor=%s metacells=%d timings=%s", donor, n_meta, group_timings)
            except Exception as exc:
                message = str(exc)
                code = message.split(":", 1)[0] if message.startswith(("INSUFFICIENT_FEATURES", "ASSIGNMENT_CHECK_FAILED", "COUNTS_SUM_MISMATCH")) else {
                    "preprocess": "PREPROCESS_FAILED", "fit": "SEACELLS_FIT_FAILED", "validate": "GROUP_OUTPUT_FAILED"}[stage]
                group.update(reason=code, elapsed_seconds=time.time() - begin)
                result["n_cells_failed"] += n
                event(code, repr(exc), donor, "ERROR", n)
                logging.exception("Donor failed")
                if isinstance(exc, (MemoryError, OSError)):
                    result["retryable"] = True
            finally:
                # Release kernel/assignment matrices before processing the next donor.
                model = model_ad = counts = weights = stored = None
                import gc
                gc.collect()
        if not outputs:
            result["status"] = "FAILED" if result["n_cells_failed"] else "SKIPPED"
            return finish()
        with measure(timings, "merge"):
            matrix, obs = stack_groups(outputs, var.index)
            merged = an.AnnData(matrix, obs=obs, var=var)
        with measure(timings, "final_validation"):
            if int(merged.obs.n_raw_cells.sum()) != int(used.sum()):
                raise ValueError("ASSIGNMENT_CHECK_FAILED: size mismatch")
            if not np.allclose(np.asarray(merged.X.sum(axis=0)).ravel(), expected_gene_totals,
                               rtol=1e-12, atol=1e-6):
                raise ValueError("COUNTS_SUM_MISMATCH: merged output")
        merged.uns["seacell_processing"] = dict(version=VERSION, counts_source=counts_source,
            fingerprint=fingerprint, donor_column=donor_col, config_json=json.dumps(config, sort_keys=True),
            unknown_donor_may_mix_individuals=bool(result["n_cells_unknown"]))
        with measure(timings, "output_write"):
            atomic_h5ad(merged, output)
        result.update(n_metacells=merged.n_obs, output_file=str(output.resolve()),
            status="PARTIAL_SUCCESS" if result["n_cells_failed"] or result["n_cells_skipped"] else "SUCCESS")
    except Exception as exc:
        result["retryable"] = isinstance(exc, (OSError, MemoryError))
        event("UNEXPECTED_ERROR", repr(exc), severity="ERROR")
        logging.exception("File failed")
        result["status"] = "FAILED"
    return finish()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("file", "in_dir", "out_dir"):
        ap.add_argument("--" + name, required=True)
    ap.add_argument("--target_obs", default="cell_type")
    ap.add_argument("--keep_all_obs", choices=["True", "False"], default="True")
    ap.add_argument("--donor_obs_keys", nargs="+", default=["donor_id"])
    ap.add_argument("--unknown-values", nargs="*", default=[])
    ap.add_argument("--input-namespace", default="")
    ap.add_argument("--min-donor-cells", type=int, default=200)
    ap.add_argument("--cells-per-metacell", type=int, default=200)
    ap.add_argument("--min-metacells", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-iter", type=int, default=10)
    ap.add_argument("--max-iter", type=int, default=100)
    ap.add_argument("--convergence-epsilon", type=float, default=1e-3)
    ap.add_argument("--result-json")
    ap.add_argument("--keep-assignment-cache", action="store_true", help="Keep completed-file checkpoints for debugging")
    args = ap.parse_args()
    if args.min_donor_cells < 20 or args.cells_per_metacell < 1 or args.min_metacells < 2:
        ap.error("Require min-donor-cells >= 20, cells-per-metacell >= 1, min-metacells >= 2")
    if args.min_iter < 1 or args.max_iter < args.min_iter or args.convergence_epsilon <= 0:
        ap.error("Invalid iteration/convergence parameters")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    try:
        result = process(args)
    except Exception as exc:
        logging.exception("Unable to start")
        result = dict(status="FAILED", retryable=False, events=[dict(code="STARTUP_FAILED", severity="ERROR", message=repr(exc))])
        if args.result_json:
            atomic_json(args.result_json, result)
    return 1 if result["status"] == "FAILED" else 0


if __name__ == "__main__":
    sys.exit(main())
