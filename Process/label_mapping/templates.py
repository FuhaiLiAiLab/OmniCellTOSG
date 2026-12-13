"""Create editable, ignored local settings without embedding private mappings or keys."""
from pathlib import Path
from .common import atomic_json


def create_local_settings(directory):
    directory = Path(directory).resolve()
    for filename in ("config.json", "private_rules.json", "study_age_rules.json", "label_resolution_rules.json"):
        if (directory / filename).exists():
            raise FileExistsError(f"Refusing to overwrite local settings: {directory / filename}")
    directory.mkdir(parents=True, exist_ok=True)
    config = dict(schema_version=1, dataset_dir="/path/to/dataset",
        bmg_dir="BMG_reference", rules_file="private_rules.json", work_dir=None,
        candidate_limit=8, confirmation_batch_size=30, drop_raw_provenance=True, pretrain_policy="notebook",
        llm=dict(enabled=True, model="gemini-3.8-flash", api_key_file="secrets/gemini_api_key.txt",
            min_confidence=0.95, max_search_rounds=2, requests_per_minute=30, retries=3,
            timeout_seconds=120, max_output_tokens=8192, max_requests=0, circuit_breaker_failures=3,
            propose_names=True, allow_broader_disease=True, allow_broader_cell_type=True))
    rules = dict(schema_version=1,
        fields={field: dict(anchors={}, skip_terms=[], normalizations={}) for field in ("cell_type", "disease")},
        sex_mapping={}, development_stage=dict(named_categories={}),
        notes=["Configure local skip terms, normalizations and sex/stage rules before use.",
               "Anchors are proposed mappings for one light LLM confirmation per unique label."])
    atomic_json(directory / "config.json", config)
    atomic_json(directory / "private_rules.json", rules)
    atomic_json(directory / "study_age_rules.json",dict(schema_version=1,rules=[]))
    atomic_json(directory / "label_resolution_rules.json",dict(schema_version=1,rules=[]))
    (directory / "secrets").mkdir(exist_ok=True)
    key_path = directory / "secrets/gemini_api_key.txt"
    if not key_path.exists():
        key_path.touch()
    print(f"Created editable local settings in {directory}; configure references, rules and the key before running")
