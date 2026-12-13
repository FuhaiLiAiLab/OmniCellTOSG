"""Scoped, evidence-backed label resolutions with explicit BMG identity checks."""
from pathlib import Path

from .agent import relation_validation_errors
from .common import norm, read_json


def rules_path(config):
    return Path(config.get("label_resolution_rules_file") or
                Path(config["rules_file"]).with_name("label_resolution_rules.json"))


def load_rules(config):
    path = rules_path(config)
    if not path.exists():
        if config.get("label_resolution_rules_file"):
            raise FileNotFoundError(f"Label resolution rules file does not exist: {path}")
        return []
    document = read_json(path)
    if document.get("schema_version") != 1 or not isinstance(document.get("rules"), list):
        raise ValueError("Unsupported label resolution rules schema")
    seen = set()
    for rule in document["rules"]:
        if not isinstance(rule, dict) or not all(isinstance(rule.get(key), str) and rule[key].strip()
                for key in ("rule_id", "field", "label", "source", "id", "ontology_id", "expanded_label")):
            raise ValueError("Label resolution rules require identity, source, target and expanded label")
        if rule["field"] not in {"cell_type", "disease"} or rule["rule_id"] in seen:
            raise ValueError("Unsupported rule field or duplicate label resolution rule_id")
        seen.add(rule["rule_id"])
        if rule.get("relation") not in {"equivalent", "broader"}:
            raise ValueError("Evidence rule relation must be equivalent or broader")
        lost = rule.get("lost_qualifiers", [])
        if not isinstance(lost, list) or not all(isinstance(value, str) and value.strip() for value in lost):
            raise ValueError("Evidence rule lost_qualifiers must be a list of nonempty strings")
        if bool(lost) != (rule["relation"] == "broader"):
            raise ValueError("Only broader evidence rules must record lost qualifiers")
        urls = rule.get("evidence_urls")
        if not isinstance(urls, list) or not urls or not all(isinstance(url, str) and
                url.startswith(("https://", "http://")) for url in urls):
            raise ValueError("Label resolution rules require public evidence URLs")
        for key in ("dataset_ids", "tissue_general", "tissue", "required_aliases"):
            if key in rule and (not isinstance(rule[key], list) or not rule[key] or not all(
                    isinstance(value, str) and value.strip() for value in rule[key])):
                raise ValueError(f"Evidence rule {key} must be a nonempty list of strings")
    return document["rules"]


def resolve(case, catalog, rules, allow_broader=True):
    context = case.get("context", {})
    matching = []
    for rule in rules:
        if case["field"] != rule["field"] or norm(case["label"]) != norm(rule["label"]):
            continue
        if norm(context.get("source")) != norm(rule["source"]):
            continue
        if any(key in rule and norm(context.get(column)) not in {norm(value) for value in rule[key]}
               for key, column in (("dataset_ids", "dataset_id"), ("tissue_general", "tissue_general"), ("tissue", "tissue"))):
            continue
        matching.append(rule)
    if not matching:
        return None
    if len(matching) != 1:
        raise ValueError(f"Conflicting label resolution rules: {[rule['rule_id'] for rule in matching]}")
    rule = matching[0]
    provenance = dict(rule_id=rule["rule_id"], evidence_urls=rule["evidence_urls"],
                      expanded_label=rule["expanded_label"], proposed_id=rule["id"])
    if catalog is None or rule["id"] not in catalog.entities:
        return dict(provenance, status="unresolved", resolution_category="no_suitable_reference",
                    reason="evidence_target_absent_from_bmg", blocked=True, candidates=[])
    entity = catalog.entities[rule["id"]]
    aliases = {norm(value) for value in entity.get("aliases", [])}
    if rule["id"] not in catalog.identifier_matches(rule["ontology_id"]) or any(
            norm(alias) not in aliases for alias in rule.get("required_aliases", [])):
        return dict(provenance, status="unresolved", resolution_category="validation_error",
                    reason="evidence_rule_bmg_identity_or_alias_changed", blocked=True, candidates=[])
    if rule["relation"] == "broader" and not allow_broader:
        return dict(provenance, status="unresolved", resolution_category="no_suitable_reference",
                    reason="evidence_rule_broader_mapping_disabled", blocked=True, candidates=[])
    errors = relation_validation_errors(dict(case, label=rule["expanded_label"]), entity,
                                        rule["relation"], rule.get("lost_qualifiers", []), allow_broader)
    if errors:
        return dict(provenance, status="unresolved", resolution_category="validation_error",
                    reason="evidence_rule_expanded_relation_invalid", validation_errors=errors,
                    blocked=True, candidates=[])
    return dict(provenance, status="mapped", id=rule["id"], name=entity["name"],
                reference_name=entity.get("reference_name", entity["name"]),
                ontology_id=rule["ontology_id"], relation=rule["relation"],
                lost_qualifiers=rule.get("lost_qualifiers", []), method="evidence_backed_rule",
                reason=rule.get("note") or "Verified source-specific label meaning and BMG identity")
