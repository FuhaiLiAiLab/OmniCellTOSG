"""Separate actionable mapping failures from controls, missing annotations and age-basis information."""
from collections import Counter
import json
from pathlib import Path

import pandas as pd
from .common import atomic_json,norm
from .normalization import MISSING_TERMS

FIELDS=("cell_type","disease","development_stage","sex")
BUCKETS=("unresolved","no_suitable_reference","uninformative","control","age_basis_unknown","non_age_time","validation_error","request_error")


def category(case,decision):
    explicit=decision.get("resolution_category")
    if explicit: return explicit
    if "request_error" in decision.get("reason","") or "circuit" in decision.get("reason",""): return "request_error"
    if decision.get("method")=="skip_llm_confirmed" or decision.get("status")=="unmapped": return "uninformative"
    if norm(case["label"]) in MISSING_TERMS: return "uninformative"
    if decision.get("status")=="mapped":
        return "control" if case["field"]=="disease" and (decision.get("is_control") or norm(decision.get("name"))=="normal") else "mapped"
    if "invalid" in decision.get("reason",""): return "validation_error"
    return "unresolved"


def finalize(cases,decisions,catalogs):
    for case in cases:
        key=case["case_id"]
        decision=dict(decisions[key])
        catalog=catalogs.get(case["field"])
        if decision.get("id") and catalog and decision["id"] in catalog.entities:
            entity=catalog.entities[decision["id"]]
            decision.update(name=entity["name"],reference_name=entity.get("reference_name",entity["name"]),
                            ontology_id=entity.get("ontology_id"))
            decision.setdefault("supported_name",entity["name"])
        decision["resolution_category"]=category(case,decision)
        if decision["resolution_category"]=="uninformative": decision["status"]="unmapped"
        decisions[key]=decision
    return decisions


def needs_review(decision):
    value=decision.get("resolution_category")
    if value in {"uninformative","control","non_age_time"}: return False
    if value=="age_basis_unknown": return True
    return decision["status"]!="mapped" and decision.get("method")!="skip_llm_confirmed"


def _save(path,records):
    atomic_json(path.with_suffix(".json"),records)
    columns=["case_id","field","label","n_rows","resolution_category","reason","method","matched_id","matched_name","context","candidates",
             "age_basis","duration_years","numeric_age","development_stage_category","birth_phase","rule_id","evidence_urls",
             "proposed_id","llm_relation","llm_lost_qualifiers","validation_errors","expanded_label"]
    rows=[dict(case_id=record["case_id"],field=record["field"],label=record["label"],n_rows=record["n_rows"],
        resolution_category=record["decision"].get("resolution_category"),reason=record["decision"].get("reason"),
        method=record["decision"].get("method"),matched_id=record["decision"].get("id"),matched_name=record["decision"].get("name"),
        context=json.dumps(record["context"],ensure_ascii=False),candidates=json.dumps(record["decision"].get("candidates",[]),ensure_ascii=False),
        age_basis=record["decision"].get("age_basis"),duration_years=record["decision"].get("duration_years"),
        numeric_age=record["decision"].get("numeric_age"),development_stage_category=record["decision"].get("category"),
        birth_phase=record["decision"].get("birth_phase"),rule_id=record["decision"].get("rule_id"),
        evidence_urls=json.dumps(record["decision"].get("evidence_urls",[])),
        proposed_id=record["decision"].get("proposed_id"),llm_relation=record["decision"].get("original_llm_relation"),
        llm_lost_qualifiers=json.dumps(record["decision"].get("original_llm_lost_qualifiers",[])),
        validation_errors=json.dumps(record["decision"].get("validation_errors",[])),
        expanded_label=record["decision"].get("expanded_label")) for record in records]
    pd.DataFrame(rows,columns=columns).to_csv(path.with_suffix(".csv"),index=False)


def write_reports(run_dir,cases,decisions,usage):
    run_dir=Path(run_dir)
    records=[dict(case,decision=decisions[case["case_id"]]) for case in cases]
    atomic_json(run_dir/"mapping_audit.json",records)
    actionable={"unresolved","no_suitable_reference","validation_error","request_error"}
    _save(run_dir/"unresolved_report",[record for record in records if record["decision"].get("resolution_category") in actionable])
    by_field={}
    for field in FIELDS:
        directory=run_dir/"reports"/field
        directory.mkdir(parents=True,exist_ok=True)
        subset=[record for record in records if record["field"]==field]
        _save(directory/"unresolved_report",[record for record in subset if record["decision"].get("resolution_category") in actionable])
        for bucket in BUCKETS:
            _save(directory/bucket,[record for record in subset if record["decision"].get("resolution_category")==bucket])
        by_field[field]=dict(total_rows=sum(record["n_rows"] for record in subset),
            outcomes={bucket:dict(cases=sum(record["decision"].get("resolution_category")==bucket for record in subset),
                                 rows=sum(record["n_rows"] for record in subset if record["decision"].get("resolution_category")==bucket)) for bucket in ("mapped",)+BUCKETS})
    statistics=dict(total_cases=len(cases),unresolved_cases=sum(decision.get("resolution_category") in actionable for decision in decisions.values()),
        intentional_unmapped_cases=sum(decision.get("resolution_category")=="uninformative" for decision in decisions.values()),
        review_needed_cases=sum(needs_review(decision) for decision in decisions.values()),
        broader_cases=sum(decision.get("relation")=="broader" for decision in decisions.values()),
        api_usage=usage,methods=dict(Counter(decision.get("method","unresolved") for decision in decisions.values())),
        unresolved_reasons=dict(Counter(decision.get("reason","unspecified") for decision in decisions.values() if decision.get("resolution_category") in actionable)),fields=by_field)
    atomic_json(run_dir/"summary.json",statistics)
    return statistics
