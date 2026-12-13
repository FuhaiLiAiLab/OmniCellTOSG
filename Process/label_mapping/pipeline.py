"""Registry-aware label normalization, review/resume and atomic output publication."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import uuid

import pandas as pd

from .agent import (GeminiClient, PROMPT_VERSION, cell_qualifiers_lost, disease_qualifiers, relation_supported)
from .catalog import Catalog
from .common import atomic_json, fingerprint, norm, publish_file, read_json, sha256_file
from .normalization import normalize_sex, normalize_stage, validate_stage_override
from .generate_gitignore import generate_dataset_gitignore
from .reporting import finalize,needs_review,write_reports
from .study_age import load_rules as load_study_age_rules, rules_path as study_age_rules_path
from .evidence_rules import load_rules as load_evidence_rules, rules_path as evidence_rules_path, resolve as resolve_evidence_rule

VERSION = "label-mapping-7"
FIELDS = ("cell_type", "disease", "development_stage", "sex")
CONTEXT_COLUMNS = ("source", "dataset_id", "tissue_general", "tissue")
OUTPUT_COLUMNS = (
    "source", "dataset_id", "suspension_type", "cell_type", "tissue_general", "tissue", "disease",
    "development_stage", "sex", "assay", "batch", "donor_id", "matrix_file_path", "matrix_row_idx",
    "CMT_id", "CMT_name", "disease_BMG_id", "disease_BMG_name", "development_stage_numeric_age",
    "development_stage_category", "birth_phase", "sex_normalized", "is_pretrain_data",
)


def load_config(path, dataset_dir=None):
    path = Path(path).resolve()
    config = read_json(path)
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported label-mapping config schema_version")
    def resolve(value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Configured paths must be nonempty strings")
        return str((path.parent / value).resolve())
    if dataset_dir is not None:
        config["dataset_dir"] = str(Path(dataset_dir).resolve())
    elif config.get("dataset_dir"):
        config["dataset_dir"] = resolve(config["dataset_dir"])
    else:
        registry_path = Path(resolve(config["dataset_registry"]))
        registry = read_json(registry_path)
        config["dataset_dir"] = str((registry_path.parent / registry["output_dir"]).resolve())
    config["bmg_dir"] = resolve(config["bmg_dir"])
    config["rules_file"] = resolve(config["rules_file"])
    if config.get("study_age_rules_file"):
        config["study_age_rules_file"] = resolve(config["study_age_rules_file"])
    if config.get("label_resolution_rules_file"):
        config["label_resolution_rules_file"] = resolve(config["label_resolution_rules_file"])
    config["work_dir"] = resolve(config["work_dir"]) if config.get("work_dir") else str(Path(config["dataset_dir"]) / "label_mapping_work")
    llm = config.setdefault("llm", dict(enabled=False))
    if type(config.get("confirmation_batch_size",30)) is not int or not 1<=config.get("confirmation_batch_size",30)<=40:
        raise ValueError("confirmation_batch_size must be an integer in [1, 40]")
    if type(config.get("candidate_limit", 8)) is not int or not 1 <= config.get("candidate_limit", 8) <= 30:
        raise ValueError("candidate_limit must be an integer in [1, 30]")
    if llm.get("enabled"):
        llm["api_key_file"] = resolve(llm["api_key_file"])
        if not 0 < llm.get("requests_per_minute", 30) <= 600:
            raise ValueError("requests_per_minute must be in (0, 600]")
        if not 0 <= llm.get("min_confidence", 0.95) <= 1:
            raise ValueError("min_confidence must be in [0, 1]")
        if type(llm.get("max_search_rounds", 2)) is not int or not 0 <= llm.get("max_search_rounds", 2) <= 3:
            raise ValueError("max_search_rounds must be in [0, 3]")
        for key, default in (("retries", 3), ("max_requests", 0)):
            if type(llm.get(key, default)) is not int or llm.get(key, default) < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        for key in ("propose_names", "allow_broader_disease", "allow_broader_cell_type"):
            if type(llm.get(key, True)) is not bool:
                raise ValueError(f"{key} must be true or false")
    if config.get("pretrain_policy", "notebook") not in {"notebook", "disabled"}:
        raise ValueError("pretrain_policy must be notebook or disabled")
    return config


def input_snapshot(config):
    root = Path(config["dataset_dir"])
    manifest_path = root / "dataset_manifest.json"
    manifest = read_json(manifest_path) if manifest_path.exists() else None
    if manifest is not None:
        metadata = manifest.get("metadata")
        if not metadata:
            raise ValueError("Dataset manifest has no committed metadata")
        path = (root / metadata["parquet"]).resolve()
        if root.resolve() not in path.parents:
            raise ValueError("Metadata snapshot path is outside the dataset directory")
        if not path.is_file():
            original=root / "cell_metadata.parquet"
            if not original.is_file():
                raise FileNotFoundError("Committed metadata snapshot and root cell_metadata.parquet are both missing; "
                                        "preserve .build_state for metadata recovery")
            if sha256_file(original)!=metadata["sha256"]:
                raise ValueError("Cannot restore metadata snapshot: root cell_metadata.parquet checksum differs from manifest")
            path.parent.mkdir(parents=True,exist_ok=True)
            publish_file(original,path)
            print(f"RESTORED_METADATA_SNAPSHOT: {path} from verified root cell_metadata.parquet",flush=True)
    else:
        path = root / "cell_metadata.parquet"
    digest = sha256_file(path)
    if manifest and digest != manifest["metadata"]["sha256"]:
        raise ValueError("Builder metadata checksum mismatch")
    info = path.stat()
    return dict(path=str(path), sha256=digest, size=info.st_size, mtime_ns=info.st_mtime_ns,
                builder_batch=manifest["imports"][-1]["batch_id"] if manifest and manifest["imports"] else None)


def reference_snapshot(config):
    root = Path(config["bmg_dir"])
    paths = [root / "cell_type_mapping_table.csv", root / "BioMedGraphica_Disease.csv",
             root / "BioMedGraphica_Disease_Display_Name.csv", Path(config["rules_file"])]
    if (root/"cl_terms.json").is_file(): paths.append(root/"cl_terms.json")
    if study_age_rules_path(config).is_file(): paths.append(study_age_rules_path(config))
    if evidence_rules_path(config).is_file(): paths.append(evidence_rules_path(config))
    return {str(path): sha256_file(path) for path in paths}


def load_catalogs(config):
    root = Path(config["bmg_dir"])
    if not (root/"cl_terms.json").exists() and (root/"cl-basic.obo").exists():
        from .prepare_cl_reference import prepare_reference
        prepare_reference(root)
    ontology=read_json(root/"cl_terms.json").get("terms",{}) if (root/"cl_terms.json").exists() else None
    if ontology is None: print("CL_REFERENCE_NOT_CONFIGURED: optional CL labels can be prepared with prepare_cl_reference.py",flush=True)
    return dict(cell_type=Catalog(root / "cell_type_mapping_table.csv", "CMT_ID", "CL_Label",ontology=ontology),
                disease=Catalog(root / "BioMedGraphica_Disease.csv", "BioMedGraphica_ID", "UMLS_Name",
                                root / "BioMedGraphica_Disease_Display_Name.csv"))


def make_cases(frame):
    missing = set(FIELDS + ("source", "dataset_id")) - set(frame.columns)
    if missing:
        raise ValueError(f"Metadata is missing required columns: {sorted(missing)}")
    labels = frame[list(FIELDS)].fillna("").astype(str)
    context = pd.DataFrame({column: frame[column].fillna("").astype(str) if column in frame else ""
                            for column in CONTEXT_COLUMNS}, index=frame.index)
    cases, assignments = [], {}
    for field in FIELDS:
        assignments[field] = pd.Series(index=frame.index, dtype="object")
        field_context=context.copy()
        if field=="development_stage" and "donor_id" in frame:
            field_context["donor_id"]=frame["donor_id"].fillna("").astype(str)
        grouped = pd.concat([field_context, labels[[field]]], axis=1) if field in {"cell_type", "disease", "development_stage"} else labels[[field]]
        columns = list(grouped.columns)
        for key, positions in grouped.groupby(columns, sort=True, dropna=False, observed=True).indices.items():
            key = key if isinstance(key, tuple) else (key,)
            values = dict(zip(columns, key))
            case_context = {column: values[column] for column in CONTEXT_COLUMNS+("donor_id",) if column in values}
            identity = dict(field=field, label=values[field], context=case_context)
            case_id = fingerprint(identity)[:24]
            evidence = {column: value for column, value in case_context.items() if column != "dataset_id" and value}
            other = "disease" if field == "cell_type" else "cell_type"
            if field in {"cell_type", "disease"}:
                other_labels = sorted(set(labels[other].iloc[positions]) - {""})
                evidence[other + "_labels"] = other_labels[:20]
                for column in ("study_title", "dataset_title", "study_description", "dataset_description"):
                    if column in frame:
                        values = sorted(set(frame[column].iloc[positions].dropna().astype(str)))
                        evidence[column] = [value[:4000] for value in values[:3] if value.strip()]
            case = dict(identity, case_id=case_id, n_rows=len(positions), evidence=evidence)
            cases.append(case)
            assignments[field].iloc[positions] = case_id
    return cases, assignments


def initial_decision(case, catalog, policy, limit):
    """Original exact matches bypass AI; curated rules and fuzzy proposals need light confirmation."""
    field, label = case["field"], case["label"]
    if field == "sex":
        return normalize_sex(label, policy)
    if field == "development_stage":
        return normalize_stage(label, policy,context=case.get("context"))
    evidence=resolve_evidence_rule(case,catalog,policy.get("label_resolution_rules",[]),
        policy.get("allow_broader_"+field,True))
    if evidence is not None:
        return evidence
    rules = policy.get("fields", {}).get(field, {})
    normalized = norm(label)
    if field=="disease" and normalized in {"ctrl","control","control group","healthy control","healthy control group","normal control","normal"}:
        return dict(status="mapped",id=None,name="normal",is_control=True,resolution_category="control",
            relation="normalized_normal",lost_qualifiers=[],method="control_rule",reason="explicit_control_label")
    normalizations = {norm(key): value for key, value in rules.get("normalizations", {}).items()}
    if field == "disease" and normalized in normalizations:
        if normalizations[normalized] != "normal":
            raise ValueError("Disease normalizations may only explicitly mark normal controls")
        if normalized == "normal":
            return dict(status="mapped",id=None,name="normal",relation="normalized_normal",lost_qualifiers=[],
                        method="curated_normal_rule",reason="original_normal_label")
        return dict(status="unresolved", proposed_name="normal", confirmation_kind="normalization",
                    reason="normalization_needs_confirmation", candidates=[])
    skip = {norm(value) for value in rules.get("skip_terms", [])}
    if normalized in {"", "nan", "none", "null", "<na>", "n/a", "not available"}:
        return dict(status="unresolved", reason="missing_label", candidates=[], blocked=True)
    if normalized in skip:
        return dict(status="unresolved", reason="uninformative_or_private_skip_term", candidates=[],
                    confirmation_kind="skip")
    identifier = catalog.preferred_exact(label)
    exact_ids = catalog.exact(label)
    if identifier is not None and (len(exact_ids)==1 or catalog.canonical_matches(label) or len(catalog.identifier_matches(label))==1):
        name = catalog.entities[identifier]["name"]
        lost = sorted(disease_qualifiers(label) - disease_qualifiers(name) if field == "disease"
                      else cell_qualifiers_lost(label, name))
        return dict(status="mapped", id=identifier, name=name, relation="broader" if lost else "equivalent",
                    lost_qualifiers=lost,reference_name=catalog.entities[identifier].get("reference_name",name),
                    method="unique_exact" if len(exact_ids) == 1 else "exact_canonical_or_reference",
                    match_score=100, reason="original_label_exact_match", exact_candidate_ids=exact_ids)
    anchors = {norm(key): value for key, value in rules.get("anchors", {}).items()}
    hint = anchors.get(normalized)
    pool = {}
    if hint:
        spec = hint if isinstance(hint, dict) else dict(name=hint)
        target = str(spec.get("id") or spec.get("name") or "").strip()
        # One legacy anchor contains a complete CSV row starting with its intended CMT ID.
        explicit = target.split(",", 1)[0]
        proposed_id = explicit if explicit in catalog.entities else catalog.preferred_exact(target)
        if proposed_id:
            pool[proposed_id] = dict(id=proposed_id,name=catalog.entities[proposed_id]["name"],
                                    matched_alias=target,retrieval_score=100)
            return dict(status="unresolved",reason="anchor_needs_confirmation",candidates=list(pool.values()),
                        proposed_id=proposed_id,confirmation_kind="anchor",anchor_hints=[hint])
        for candidate in catalog.search(target, limit):
            pool.setdefault(candidate["id"], candidate)
    for candidate in catalog.search(label, limit):
        pool.setdefault(candidate["id"], candidate)
    candidates = list(pool.values())
    candidates=catalog.collapse_candidates(candidates)
    return dict(status="unresolved", reason="mapping_needs_confirmation", candidates=candidates,
                proposed_id=candidates[0]["id"] if candidates else None,
                confirmation_kind="anchor" if hint else "fuzzy", anchor_hints=[hint] if hint else [])


def _event(run_dir, event, **details):
    payload = dict(time_utc=datetime.now(timezone.utc).isoformat(), event=event, **details)
    with (Path(run_dir) / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False) + "\n")


def resolve_cases(cases, catalogs, policy, config, run_dir, no_llm=False, retry_unresolved=False, client_factory=GeminiClient):
    from .confirmation import BatchConfirmer
    legacy_dir = Path(config["work_dir"]) / "cache"
    cache_references={path:digest for path,digest in reference_snapshot(config).items()
                      if Path(path).name!="cl_terms.json" and Path(path) not in {study_age_rules_path(config),evidence_rules_path(config)}}
    identity = dict(version="light-confirmation-1",prompt=PROMPT_VERSION,references=cache_references,
                    llm={key:value for key,value in config["llm"].items() if key!="api_key_file"},
                    candidate_limit=config.get("candidate_limit",8))
    legacy_identity = dict(version="label-mapping-3",prompt=PROMPT_VERSION,references=identity["references"],
                           llm=identity["llm"],no_llm=no_llm,candidate_limit=identity["candidate_limit"])
    decisions,initial_memo,groups = {},{},{}
    scoped_labels={(rule["field"],norm(rule["label"])) for rule in policy.get("label_resolution_rules",[])}
    print(f"Preparing rule matches for {len(cases)} contextual cases; no LLM calls during this stage",flush=True)
    for case in cases:
        label_key = case["field"],norm(case["label"])
        if case["field"]=="development_stage" or label_key in scoped_labels:
            label_key += (fingerprint(case.get("context",{})),)
        if label_key not in initial_memo:
            initial_memo[label_key] = initial_decision(case,catalogs.get(case["field"]),policy,config.get("candidate_limit",8))
        initial = initial_memo[label_key]
        if "confirmation_kind" not in initial:
            decisions[case["case_id"]] = initial
            continue
        # Reuse old fully verified non-anchor mappings without trusting old rejected/skip entries.
        if not retry_unresolved and initial["confirmation_kind"]=="fuzzy":
            old_key = fingerprint(dict(identity=legacy_identity,case={key:value for key,value in case.items() if key!="n_rows"}))
            old_path = legacy_dir / (old_key+".json")
            if old_path.exists():
                old = read_json(old_path)
                if old.get("status")=="mapped" and old.get("method")=="llm_verified":
                    decisions[case["case_id"]] = old
                    continue
        key = fingerprint([case["field"],norm(case["label"])])[:24]
        groups.setdefault(key,dict(initial=initial,cases=[]))["cases"].append(case)
    print(f"Mapping plan: {len(cases)} contextual cases, {len(initial_memo)} unique field/label pairs, "
          f"{len(decisions)} exact/rule/reused cases, {len(groups)} unique labels needing confirmation",flush=True)
    confirmer = BatchConfirmer(config,catalogs,policy,identity,client_factory,
        lambda event,**details:_event(run_dir,event,**details),no_llm,retry_unresolved)
    decisions.update(confirmer.resolve(groups))
    finalize(cases,decisions,catalogs)
    for number,case in enumerate(cases,1):
        decision = decisions[case["case_id"]]
        _event(run_dir,"CASE_RESOLVED",case_id=case["case_id"],field=case["field"],status=decision["status"],
               method=decision.get("method"),reason=decision.get("reason"))
        print(f"Mapping [{number}/{len(cases)}] {case['field']}: {case['label']!r} -> {decision['status']} "
              f"({decision.get('method',decision.get('reason'))})",flush=True)
    client = confirmer.client
    usage = dict(requests=client.requests,**client.usage) if client is not None else dict(requests=0)
    usage.update(unique_labels=len(initial_memo),confirmation_labels=len(groups))
    return decisions,usage


def review_document(run_id, signature, cases, decisions):
    return dict(schema_version=1, run_id=run_id, signature=signature,
        instructions="Fill selected_id OR an unambiguous canonical selected_name. Blank entries remain unmapped. "
                     "For general disease/cell-type parents set selected_relation=broader and selected_lost_qualifiers; "
                     "acute/chronic losses are also detected automatically. "
                     "For stages use selected_category and selected_birth_phase; numeric age must agree with an explicit source duration. "
                     "Never assign a point age to a coarse stage. Do not edit case identifiers.",
        items=[dict(case, reason=decisions[case["case_id"]].get("reason"),
                    candidates=decisions[case["case_id"]].get("candidates", []),
                    selected_id="", selected_name="", selected_category="", selected_numeric_age=None,
                    selected_birth_phase="", selected_relation="", selected_lost_qualifiers=[], note="")
               for case in cases if needs_review(decisions[case["case_id"]])])


def apply_review(document, state, cases, decisions, catalogs):
    if document.get("schema_version") != 1 or document.get("signature") != state["signature"] or document.get("run_id") != state["run_id"]:
        raise ValueError("Review file does not belong to this mapping run")
    expected = {case["case_id"]: case for case in cases if needs_review(decisions[case["case_id"]])}
    seen = set()
    for entry in document["items"]:
        case_id = entry["case_id"]
        if case_id in seen or case_id not in expected:
            raise ValueError("Duplicate or unexpected review case_id")
        seen.add(case_id)
        case = expected[case_id]
        if any(entry.get(key) != case[key] for key in ("field", "label", "context")):
            raise ValueError(f"Review case identity changed: {case_id}")
        if case["field"] in catalogs:
            if not (entry.get("selected_id") or entry.get("selected_name")):
                continue
            if case["field"] == "disease" and not entry.get("selected_id") and norm(entry.get("selected_name")) == "normal":
                decisions[case_id] = dict(status="mapped", id=None, name="normal", relation="normalized_normal", lost_qualifiers=[],
                                          method="human_review", reason=entry.get("note", "human_review"))
                continue
            identifier = catalogs[case["field"]].resolve_human(entry.get("selected_id"), entry.get("selected_name"))
            name = catalogs[case["field"]].entities[identifier]["name"]
            missing = (disease_qualifiers(case["label"]) - disease_qualifiers(name) if case["field"] == "disease"
                       else cell_qualifiers_lost(case["label"], name))
            relation = entry.get("selected_relation") or ("broader" if missing else "human_confirmed")
            lost = entry.get("selected_lost_qualifiers") or sorted(missing)
            if not isinstance(lost, list) or not all(isinstance(item, str) and item.strip() for item in lost):
                raise ValueError("Reviewed lost qualifiers must be a list of nonempty strings")
            if relation not in {"broader", "equivalent", "human_confirmed"}:
                raise ValueError("Invalid reviewed mapping relation")
            if relation != "human_confirmed" and not relation_supported(case, dict(name=name), relation, lost, True):
                raise ValueError("Reviewed mapping relation or lost qualifiers disagree with the labels")
            if relation == "human_confirmed" and missing:
                raise ValueError("Mark the mapping as broader when dropping explicit disease/cell-type qualifiers")
            decisions[case_id] = dict(status="mapped", id=identifier,
                name=name, relation=relation, lost_qualifiers=lost, method="human_review", reason=entry.get("note", "human_review"))
        elif case["field"] == "sex" and entry.get("selected_name"):
            name = norm(entry["selected_name"])
            if name not in {"female", "male", "intersex"}:
                raise ValueError("Reviewed sex must be female, male, intersex, or left blank")
            decisions[case_id] = dict(status="mapped", name=name, method="human_review", reason=entry.get("note", "human_review"))
        elif case["field"] == "development_stage" and any(entry.get(key) not in (None, "") for key in
                ("selected_category", "selected_numeric_age", "selected_birth_phase")):
            decisions[case_id] = validate_stage_override(entry, case["label"])
    if seen != set(expected):
        raise ValueError("Review entries were removed; leave selections blank instead of deleting entries")


def pretrain_flags(frame):
    """Preserve notebook selection, including unmapped diseases and source-qualified studies."""
    disease = frame["disease_BMG_name"].fillna("").map(norm)
    celltype = frame["CMT_name"].fillna("").map(norm)
    source = frame["source"].fillna("").astype(str)
    dataset = frame["dataset_id"].fillna("").astype(str)
    missing = dataset.map(norm).isin({"", "unknown", "nan", "none"})
    fallback = frame.get("input_file_id", frame.get("raw_file", frame.get("matrix_file_path", pd.Series(frame.index.astype(str), index=frame.index))))
    dataset = dataset.where(~missing, "missing-study:" + fallback.fillna("").astype(str))
    study = pd.Series(list(zip(source, dataset)), index=frame.index)
    tissue = frame["tissue_general"].fillna("").map(norm) if "tissue_general" in frame else pd.Series("", index=frame.index)
    row_unknown = disease.isin({"", "unknown"}) | celltype.isin({"", "unknown"})
    unknown_study = row_unknown.groupby(study).transform("any")
    flags = unknown_study.copy()
    for _, tissue_indices in tissue[~unknown_study].groupby(tissue[~unknown_study], sort=True).groups.items():
        indices = pd.Index(tissue_indices)
        if disease.loc[indices].eq("normal").all():
            flags.loc[indices] = True
            continue
        groups = study.loc[indices].groupby(study.loc[indices]).groups
        sizes = {key: len(rows) for key, rows in groups.items()}
        disease_sets = {key: set(disease.loc[rows]) for key, rows in groups.items()}
        pure_normal = [key for key, values in disease_sets.items() if values == {"normal"}]
        if pure_normal:
            selected = min(pure_normal, key=lambda key: (sizes[key], key))
            flags.loc[groups[selected]] = True
            continue
        occurrences = Counter(value for values in disease_sets.values() for value in values if value != "normal")
        protected = {key for key, values in disease_sets.items() if any(value != "normal" and occurrences[value] == 1 for value in values)}
        candidates = [key for key in groups if key not in protected]
        if len(groups) > 1 and candidates:
            selected = min(candidates, key=lambda key: (sizes[key], key))
            flags.loc[groups[selected]] = True
    return flags.astype(bool)


def enhanced_metadata(frame, assignments, decisions, config):
    result = frame.copy()
    for field, output_id, output_name in (("cell_type", "CMT_id", "CMT_name"),
                                          ("disease", "disease_BMG_id", "disease_BMG_name")):
        resolved = {key: decision for key, decision in decisions.items() if decision["status"] == "mapped"}
        result[output_id] = assignments[field].map({key: decision.get("id") for key, decision in resolved.items()}).astype("string")
        result[output_name] = assignments[field].map({key: decision.get("name") for key, decision in resolved.items()}).astype("string")
    for output, key in (("development_stage_numeric_age", "numeric_age"),
                        ("development_stage_category", "category"), ("birth_phase", "birth_phase")):
        values = {case_id: decision.get(key) for case_id, decision in decisions.items() if decision["status"] == "mapped"}
        result[output] = assignments["development_stage"].map(values)
        result[output] = (pd.to_numeric(result[output], errors="raise").astype("Float64")
                          if key == "numeric_age" else result[output].astype("string"))
    result["sex_normalized"] = assignments["sex"].map({key: decision.get("name") for key, decision in decisions.items()
                                                      if decision["status"] == "mapped"}).astype("string")
    if "tissue_general" in result:
        result["tissue_general"] = result["tissue_general"].astype("string").str.replace("_", " ", regex=False)
    if config.get("pretrain_policy", "notebook") == "notebook":
        result["is_pretrain_data"] = pretrain_flags(result)
    columns=[column for column in OUTPUT_COLUMNS if column in result]
    if not config.get("drop_raw_provenance",True):
        columns += [column for column in ("n_raw_cells","raw_file","raw_file_indices") if column in result]
    # All mapping relations, rule evidence, status flags and builder provenance stay in audit/snapshots.
    return result.loc[:,columns]


def assert_inputs_unchanged(config, state):
    current=input_snapshot(config)
    if any(current.get(key)!=state["input"].get(key) for key in ("path","sha256","size","builder_batch")):
        raise ValueError("Input metadata changed after preparation; start a new mapping run")
    if reference_snapshot(config) != state["references"]:
        raise ValueError("BMG references or private rules changed after preparation; start a new mapping run")


def publish(config, state, frame, assignments, decisions, cases, usage,catalogs=None):
    assert_inputs_unchanged(config, state)
    study_policy=dict(study_age_rules=load_study_age_rules(config))
    # Protect the output contract even if a cache/review decision has an invalid point age.
    for case in cases:
        if case["field"] != "development_stage":
            continue
        decision = decisions[case["case_id"]]
        age = decision.get("numeric_age")
        if age is not None:
            expected=normalize_stage(case["label"],study_policy,context=case.get("context"))
            if expected.get("age_basis") in {"culture_time","gestational","post_fertilization","prenatal_unspecified"}:
                raise ValueError("A study-specific prenatal or culture duration cannot become a postnatal numeric age")
            validate_stage_override(dict(selected_numeric_age=age, selected_category=decision.get("category"),
                selected_birth_phase=decision.get("birth_phase")), case["label"])
    root, run_dir = Path(config["dataset_dir"]), Path(state["run_dir"])
    finalize(cases,decisions,catalogs or load_catalogs(config))
    enriched = enhanced_metadata(frame, assignments, decisions, config)
    statistics = write_reports(run_dir, cases, decisions, usage)
    # Snapshot outputs are prepared before the mapping manifest publication point.
    files = {}
    for extension in ("parquet", "csv"):
        path = run_dir / f"cell_metadata_with_mappings.{extension}"
        temporary = path.with_name(path.name + ".tmp")
        if extension == "parquet":
            enriched.to_parquet(temporary, index=False)
        else:
            enriched.to_csv(temporary, index=False, na_rep="")
        temporary.replace(path)
        files[extension] = str(path)
    manifest = dict(schema_version=1, version=VERSION, run_id=state["run_id"], input=state["input"],
                    references=state["references"], signature=state["signature"], outputs=files,
                    parquet_sha256=sha256_file(files["parquet"]), n_rows=len(enriched),
                    summary=statistics, pretrain_policy=config.get("pretrain_policy", "notebook"))
    # Recheck the builder pointer after potentially slow CSV export.
    assert_inputs_unchanged(config, state)
    atomic_json(root / "label_mapping_manifest.json", manifest)
    repair_output_aliases(config, manifest)
    state["status"] = "published"
    atomic_json(run_dir / "run_state.json", state)
    _event(run_dir, "PUBLISHED", n_rows=len(enriched), unresolved_cases=statistics["unresolved_cases"])
    print(f"Published {len(enriched)} rows; {statistics['unresolved_cases']} unresolved cases remain blank", flush=True)
    print(f"Reports by field: {run_dir / 'reports'}",flush=True)
    print(f"Informational cases: {statistics['intentional_unmapped_cases']} uninformative; "
          f"{sum(value['outcomes']['age_basis_unknown']['cases'] for value in statistics['fields'].values())} need age-basis confirmation",flush=True)
    return manifest


def repair_output_aliases(config, manifest):
    root = Path(config["dataset_dir"])
    if sha256_file(manifest["outputs"]["parquet"]) != manifest["parquet_sha256"]:
        raise ValueError("Published mapped metadata checksum mismatch")
    for extension, source in manifest["outputs"].items():
        publish_file(source, root / f"cell_metadata_with_mappings.{extension}")


def run(config_path, mode="auto", no_llm=False, retry_unresolved=False, client_factory=GeminiClient, dataset_dir=None):
    if mode not in {"auto", "review"}:
        raise ValueError("mode must be auto or review")
    config = load_config(config_path, dataset_dir)
    root, work = Path(config["dataset_dir"]), Path(config["work_dir"])
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    generate_dataset_gitignore(root)
    work.mkdir(parents=True, exist_ok=True)
    previous_manifest = root / "label_mapping_manifest.json"
    missing_previous_outputs = []
    if previous_manifest.exists():
        previous = read_json(previous_manifest)
        missing_previous_outputs = [str(path) for path in previous["outputs"].values() if not Path(path).is_file()]
        if missing_previous_outputs:
            print("PREVIOUS_MAPPING_SNAPSHOT_MISSING: starting a fresh run from original metadata; "
                  "existing root outputs will be replaced only after successful publication", flush=True)
        else:
            repair_output_aliases(config, previous)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    run_dir = work / "runs" / run_id
    run_dir.mkdir(parents=True)
    try:
        if missing_previous_outputs:
            _event(run_dir, "PREVIOUS_MAPPING_SNAPSHOT_MISSING", missing_outputs=missing_previous_outputs,
                   action="rebuild_from_original_metadata")
        snapshot = input_snapshot(config)
        catalogs = load_catalogs(config)
        references = reference_snapshot(config)
        frame = pd.read_parquet(snapshot["path"]).reset_index(drop=True)
        if frame.empty:
            raise ValueError("Input metadata contains no rows")
        policy = read_json(config["rules_file"])
        if policy.get("schema_version") != 1:
            raise ValueError("Unsupported private rules schema_version")
        policy["study_age_rules"]=load_study_age_rules(config)
        policy["label_resolution_rules"]=load_evidence_rules(config)
        for field in ("cell_type","disease"):
            policy["allow_broader_"+field]=config["llm"].get("allow_broader_"+field,True)
        print(f"Evidence-backed label rules: {len(policy['label_resolution_rules'])}",flush=True)
        cases, assignments = make_cases(frame)
        state = dict(schema_version=1, version=VERSION, run_id=run_id, run_dir=str(run_dir), config=config, input=snapshot,
                     references=references, status="preparing", no_llm=no_llm,
                     signature=fingerprint(dict(input=snapshot, references=references, config=config, version=VERSION)))
        atomic_json(run_dir / "run_state.json", state)
        decisions, usage = resolve_cases(cases, catalogs, policy, config, run_dir, no_llm, retry_unresolved, client_factory)
        atomic_json(run_dir / "decisions.json", decisions)
        atomic_json(run_dir / "api_usage.json", usage)
        if mode == "review":
            write_reports(run_dir, cases, decisions, usage)
        review_path = run_dir / "pending_review.json"
        atomic_json(review_path, review_document(run_id, state["signature"], cases, decisions))
        state["status"] = "awaiting_review" if mode == "review" else "ready_to_publish"
        atomic_json(run_dir / "run_state.json", state)
        atomic_json(work / "active_run.json", dict(run_dir=str(run_dir)))
        if mode == "review":
            print(f"Review prepared: {review_path}", flush=True)
            print("Fill selections, leave unresolved entries blank, then run the resume command", flush=True)
            return state
        return publish(config, state, frame, assignments, decisions, cases, usage,catalogs=catalogs)
    except Exception as exc:
        _event(run_dir, "RUN_FAILED", error_type=type(exc).__name__, message=str(exc))
        print(f"MAPPING_STOPPED: {type(exc).__name__}: {exc}", flush=True)
        raise


def resume(config_path, review_path=None, dataset_dir=None):
    config = load_config(config_path, dataset_dir)
    generate_dataset_gitignore(config["dataset_dir"])
    if review_path:
        review_path = Path(review_path).resolve()
        run_dir = review_path.parent
    else:
        active = read_json(Path(config["work_dir"]) / "active_run.json")
        run_dir = Path(active["run_dir"])
        review_path = run_dir / "pending_review.json"
    state = read_json(run_dir / "run_state.json")
    if state.get("version") != VERSION:
        raise ValueError("Mapping code version changed; run again to prepare fresh decisions and review")
    if state["config"] != config:
        raise ValueError("Mapping configuration changed; resume with the original configuration")
    manifest_path = Path(config["dataset_dir"]) / "label_mapping_manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest["run_id"] == state["run_id"]:
            repair_output_aliases(config, manifest)
            print("This mapping run is already published; output aliases repaired", flush=True)
            return manifest
        if state["status"] == "published":
            raise ValueError("This review belongs to a superseded run; do not republish older mapped metadata")
    try:
        assert_inputs_unchanged(config, state)
        frame = pd.read_parquet(state["input"]["path"]).reset_index(drop=True)
        cases, assignments = make_cases(frame)
        decisions = read_json(run_dir / "decisions.json")
        catalogs = load_catalogs(config)
        if state["status"] == "awaiting_review":
            apply_review(read_json(review_path), state, cases, decisions, catalogs)
        elif state["status"] != "ready_to_publish":
            raise ValueError(f"Run is not ready for resume: {state['status']}")
        usage = read_json(run_dir / "api_usage.json")
        return publish(config, state, frame, assignments, decisions, cases, usage,catalogs=catalogs)
    except Exception as exc:
        _event(run_dir, "RESUME_FAILED", error_type=type(exc).__name__, message=str(exc))
        raise
