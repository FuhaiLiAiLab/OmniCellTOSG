"""Evidence-backed interpretation of bare durations within a study or donor subset."""
import re
from pathlib import Path

from .common import norm, read_json

BASES = {"gestational", "post_fertilization", "prenatal_unspecified", "postnatal", "culture_time"}
BARE_DURATION = re.compile(r"\d+(?:\.\d+)?\s*[dw]", re.IGNORECASE)


def rules_path(config):
    return Path(config.get("study_age_rules_file") or Path(config["rules_file"]).with_name("study_age_rules.json"))


def load_rules(config):
    path = rules_path(config)
    if not path.exists():
        if config.get("study_age_rules_file"):
            raise FileNotFoundError(f"Study age rules file does not exist: {path}")
        return []
    document = read_json(path)
    if document.get("schema_version") != 1 or not isinstance(document.get("rules"), list):
        raise ValueError("Unsupported study age rules schema")
    identifiers = set()
    for rule in document["rules"]:
        if not isinstance(rule, dict):
            raise ValueError("Each study age rule must be an object")
        if not all(isinstance(rule.get(key), str) and rule[key].strip() for key in
                   ("rule_id", "source", "dataset_id", "age_basis")):
            raise ValueError("Study age rules require rule_id, source, dataset_id and age_basis")
        if rule["rule_id"] in identifiers or rule["age_basis"] not in BASES:
            raise ValueError("Duplicate study age rule_id or unsupported age basis")
        identifiers.add(rule["rule_id"])
        evidence = rule.get("evidence_urls")
        if not isinstance(evidence, list) or not evidence or not all(
                isinstance(url, str) and url.startswith(("https://", "http://")) for url in evidence):
            raise ValueError("Study age rules require public evidence URLs")
        for key in ("donor_ids", "labels"):
            if key in rule and (not isinstance(rule[key], list) or not rule[key] or not all(
                    isinstance(value, str) and value.strip() for value in rule[key])):
                raise ValueError(f"Study age rule {key} must be a nonempty list of strings")
    return document["rules"]


def apply_rule(label, context, rules, duration):
    """Never treat a culture duration as the donor's chronological age."""
    if not BARE_DURATION.fullmatch(norm(label)) or duration is None:
        return None
    context = context or {}
    matching = []
    for rule in rules:
        if any(norm(context.get(key)) != norm(rule[key]) for key in ("source", "dataset_id")):
            continue
        if "donor_ids" in rule and norm(context.get("donor_id")) not in {norm(value) for value in rule["donor_ids"]}:
            continue
        if "labels" in rule and norm(label) not in {norm(value) for value in rule["labels"]}:
            continue
        matching.append(rule)
    if not matching:
        return None
    if len(matching) != 1:
        raise ValueError(f"Conflicting study age rules: {[rule['rule_id'] for rule in matching]}")
    rule = matching[0]
    basis = rule["age_basis"]
    result = dict(status="mapped", numeric_age=None, category=None, birth_phase=None,
                  duration_years=duration, age_basis=basis, method="study_age_rule",
                  rule_id=rule["rule_id"], evidence_urls=rule["evidence_urls"],
                  reason=rule.get("note") or "Age basis established from study-specific evidence")
    if basis == "culture_time":
        result.update(resolution_category="non_age_time", reason=rule.get("note") or
                      "Culture or differentiation time is not the donor's age")
    elif basis == "postnatal":
        from .normalization import age_category
        result.update(numeric_age=duration, category=age_category(duration), birth_phase="post-birth")
    else:
        weeks = duration * 365.25 / 7
        if not 0 < weeks <= 45:
            result.update(status="unresolved", resolution_category="validation_error",
                          reason="Study-specific prenatal duration is outside the supported range")
            return result
        result["birth_phase"] = "pre-birth"
        if basis == "prenatal_unspecified":
            result["category"] = "embryonic" if weeks <= 8 else "fetal" if weeks > 10 else None
            if result["category"] is None:
                result["possible_categories"] = ["embryonic", "fetal"]
        else:
            result["category"] = "embryonic" if weeks <= (10 if basis == "gestational" else 8) else "fetal"
    return result
