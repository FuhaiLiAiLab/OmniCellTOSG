"""Local BMG catalogs: preserve ambiguous synonyms instead of taking the first hit."""
from collections import defaultdict
from difflib import SequenceMatcher
import csv
import re

from .common import norm
try:
    from rapidfuzz.fuzz import ratio as fast_ratio
except ImportError:
    fast_ratio = None


def tokens(value):
    return set(re.findall(r"[a-z0-9]+", norm(value)))


def trigrams(value):
    value = norm(value)
    return {value[i:i + 3] for i in range(max(0, len(value) - 2))}


class Catalog:
    def __init__(self, path, id_column, name_column, display_path=None,ontology=None):
        self.entities = {}
        self.reference_order = {}
        self.exact_index = defaultdict(set)
        self.identifier_index = defaultdict(set)
        self.canonical_index = defaultdict(set)
        self.ontology_index=defaultdict(set)
        self.token_index = defaultdict(set)
        self.gram_index = defaultdict(set)
        self.acronym_index = defaultdict(set)
        self.term_entities = defaultdict(set)
        display = {}
        if display_path:
            with open(display_path, encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    identifier, name = row.get(id_column, "").strip(), row.get("BMG_Disease_Name", "").strip()
                    if identifier and name:
                        if identifier in display and display[identifier] != name:
                            raise ValueError(f"Conflicting display names for {identifier}")
                        display[identifier] = name
        with open(path, encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not {id_column, name_column}.issubset(reader.fieldnames or []):
                raise ValueError(f"Catalog is missing required columns: {path}")
            for row in reader:
                identifier = row[id_column].strip()
                if not identifier:
                    continue
                name = display.get(identifier) or row[name_column].strip()
                if not name:
                    raise ValueError(f"No canonical name for {identifier}")
                if identifier not in self.entities:
                    self.reference_order[identifier] = len(self.reference_order)
                ontology_ids=[value.strip() for value in (row.get("CL_ID") or "").split(";") if value.strip() in (ontology or {})]
                ontology_term=(ontology or {}).get(ontology_ids[0],{}) if len(ontology_ids)==1 else {}
                preferred_name=ontology_term.get("name",name)
                entity = self.entities.setdefault(identifier, dict(id=identifier, name=preferred_name,reference_name=name,
                    ontology_id=ontology_ids[0] if len(ontology_ids)==1 else None,aliases=[]))
                if entity["reference_name"] != name:
                    raise ValueError(f"Conflicting canonical names for {identifier}")
                self.exact_index[norm(identifier)].add(identifier)
                self.identifier_index[norm(identifier)].add(identifier)
                for column, raw in row.items():
                    if not column or column == id_column:
                        continue
                    for term in re.split(r"[;|]", raw or ""):
                        term = term.strip()
                        if not term:
                            continue
                        self.exact_index[norm(term)].add(identifier)
                        if column.endswith("_ID") or column.endswith("_id"):
                            self.identifier_index[norm(term)].add(identifier)
                            continue
                        self.term_entities[norm(term)].add(identifier)
                        if term not in entity["aliases"]:
                            entity["aliases"].append(term)
                self.exact_index[norm(name)].add(identifier)
                self.canonical_index[norm(name)].add(identifier)
                for canonical_part in name.split(";"):
                    if canonical_part.strip():
                        self.canonical_index[norm(canonical_part)].add(identifier)
                self.term_entities[norm(name)].add(identifier)
                for term_label in ([preferred_name]+ontology_term.get("synonyms",[])) if ontology_term else []:
                    self.ontology_index[norm(term_label)].add(identifier)
                    self.exact_index[norm(term_label)].add(identifier)
                    self.term_entities[norm(term_label)].add(identifier)
        if not self.entities:
            raise ValueError(f"Empty catalog: {path}")
        for term in self.term_entities:
            words = tokens(term)
            for token in words:
                self.token_index[token].add(term)
            for gram in trigrams(term):
                self.gram_index[gram].add(term)
            initials = "".join(word[0] for word in re.findall(r"[a-z0-9]+", term))
            if 2 <= len(initials) <= 8:
                self.acronym_index[initials].add(term)
        self._search_cache = {}

    def exact(self, label):
        return sorted(self.exact_index.get(norm(label), set()))

    def identifier_matches(self, label):
        return sorted(self.identifier_index.get(norm(label), set()))

    def canonical_matches(self,label):
        return sorted(self.ontology_index.get(norm(label)) or self.canonical_index.get(norm(label),set()))

    def preferred_exact(self, label):
        """Prefer canonical names, then preserve the notebook's reference-row tie-break."""
        candidates = (self.identifier_index.get(norm(label)) or self.ontology_index.get(norm(label)) or self.canonical_index.get(norm(label))
                      or self.exact_index.get(norm(label)) or set())
        return min(candidates,key=self.reference_order.__getitem__,default=None)

    def resolve_human(self, identifier="", label=""):
        identifier, label = str(identifier or "").strip(), str(label or "").strip()
        if identifier:
            if identifier not in self.entities:
                raise ValueError(f"Unknown BMG/CMT ID: {identifier}")
            if label and norm(label) != norm(self.entities[identifier]["name"]):
                raise ValueError(f"Review ID and canonical name disagree: {identifier}")
            return identifier
        matches = [key for key, entity in self.entities.items() if norm(entity["name"]) == norm(label)]
        if len(matches) != 1:
            raise ValueError(f"Review label is missing or ambiguous: {label}")
        return matches[0]

    def collapse_candidates(self,candidates):
        """Same preferred display label uses a stable reference-row representative, with aliases retained."""
        groups={}
        for candidate in candidates:
            identifier=candidate["id"]
            name=self.entities[identifier]["name"]
            groups.setdefault(norm(name),[]).append(candidate)
        result=[]
        for items in groups.values():
            ids={item["id"] for item in items}
            representative=min(ids,key=self.reference_order.__getitem__)
            chosen=dict(next(item for item in items if item["id"]==representative))
            chosen["name"]=self.entities[representative]["name"]
            if len(ids)>1:
                chosen["same_label_reference_ids"]=sorted(ids,key=self.reference_order.__getitem__)
            result.append(chosen)
        return result

    def search(self, query, limit=8):
        key = norm(query), limit
        if key in self._search_cache:
            return self._search_cache[key]
        query_norm = key[0]
        counts = defaultdict(float)
        for token in tokens(query):
            for term in self.token_index.get(token, ()):
                counts[term] += 8
        for gram in trigrams(query):
            for term in self.gram_index.get(gram, ()):
                counts[term] += 1
        for term in self.acronym_index.get(query_norm, ()):
            counts[term] += 20
        for identifier in self.exact(query):
            counts[norm(self.entities[identifier]["name"])] += 10000
        shortlist = sorted(counts, key=lambda term: (-counts[term], term))[:1500]
        scores = {}
        for term in shortlist:
            score = (fast_ratio(query_norm,term) if fast_ratio is not None
                     else SequenceMatcher(None, query_norm, term, autojunk=False).ratio()*100)
            if query_norm in self.acronym_index and term in self.acronym_index[query_norm]:
                score = max(score, 85)
            for identifier in self.term_entities[term]:
                if identifier not in scores or score > scores[identifier][0]:
                    scores[identifier] = score, term
        result = [dict(id=identifier, name=self.entities[identifier]["name"],
                       matched_alias=term, retrieval_score=round(score, 2))
                  for identifier, (score, term) in sorted(scores.items(), key=lambda item: (-item[1][0], item[0]))[:limit]]
        self._search_cache[key] = result
        return result
