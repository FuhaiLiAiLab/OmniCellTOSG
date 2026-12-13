"""One-way age normalization: precise durations may yield categories, never the reverse."""
import math
import re
from .common import norm

AGE_CATEGORIES = ("newborn", "infant", "preschool child", "child", "adolescent", "young adult",
                  "adult", "middle aged", "aged", "80 and over", "embryonic", "fetal", "pediatric", "juvenile")
PRENATAL = r"post[- ]fertili[sz]ation|post[- ]conception|gestational|\blmp\b|carnegie|embryo|fetal|foetal|blastula|organogenesis"


def age_category(age):
    if not math.isfinite(age) or age < 0:
        raise ValueError("Age must be finite and nonnegative")
    for upper, label in ((28 / 365.25, "newborn"), (1, "infant"), (6, "preschool child"),
                         (13, "child"), (19, "adolescent"), (25, "young adult"),
                         (45, "adult"), (65, "middle aged"), (80, "aged")):
        if age < upper:
            return label
    return "80 and over"


def duration_years(label, allow_unspecified=False):
    """Parse a complete explicit postnatal duration, including compound year/month ages."""
    value = norm(re.sub(r"\bhuman\b", "", norm(label)))
    if re.search(PRENATAL, value):
        return None
    explicitly_postnatal = bool(re.search(r"\bold\b|[- ]old\b|\bpostnatal\b|\bpost[- ]birth\b", value))
    value = re.sub(r"^(?:aged?|postnatal|post[- ]birth)\s*[:=]?\s*", "", value)
    value = re.sub(r"(?:[- ]old)?(?:\s+stage)?$", "", value).strip()
    unit = r"years?|yrs?|months?|mos?|weeks?|wks?|days?|[ymwd]"
    pattern = re.compile(r"(\d+(?:\.\d+)?)\s*-?\s*(" + unit + r")(?![a-z])")
    matches = list(pattern.finditer(value))
    if not matches:
        return None
    previous_end, previous_rank, total = 0, 5, 0.0
    for match in matches:
        if not re.fullmatch(r"\s*(?:,|and)?\s*", value[previous_end:match.start()]):
            return None
        amount, units = float(match.group(1)), match.group(2)
        if not math.isfinite(amount):
            return None
        if units.startswith("y"):
            rank, factor = 4, 1
        elif units.startswith("m"):
            rank, factor = 3, 1 / 12
        elif units.startswith("w"):
            rank, factor = 2, 7 / 365.25
        else:
            rank, factor = 1, 1 / 365.25
        if rank >= previous_rank or (rank <= 2 and not explicitly_postnatal and not allow_unspecified):
            return None
        total += amount * factor
        previous_end, previous_rank = match.end(), rank
    if value[previous_end:].strip() or not math.isfinite(total):
        return None
    return total


def precise_age_years(label):
    return duration_years(label,allow_unspecified=False)


MISSING_TERMS={"", "unknown", "unclassified", "unannotated", "unannoted", "nan", "none", "null", "<na>", "n/a", "not available", "not reported"}
ORDINALS={"first":1,"second":2,"third":3,"fourth":4,"fifth":5,"sixth":6,"seventh":7,"eighth":8,"ninth":9,"tenth":10}


def normalize_sex(label, policy):
    if norm(label) in MISSING_TERMS:
        return dict(status="unmapped",resolution_category="uninformative",method="uninformative",reason="sex_not_annotated")
    value = {norm(key): value for key, value in policy.get("sex_mapping", {}).items()}.get(norm(label))
    if value in {"female", "male", "intersex"}:
        return dict(status="mapped", name=value, method="sex_rule", reason="explicit_sex_label")
    return dict(status="unresolved", reason="unsupported_sex_label")


def range_result(lower,upper,category=None,upper_inclusive=True):
    boundaries=[0,28/365.25,1,6,13,19,25,45,65,80]
    samples=[lower]+[point for point in boundaries if point>lower and (upper is None or point<upper or (upper_inclusive and point==upper))]
    possible=[category] if category else list(dict.fromkeys(age_category(point) for point in samples))
    return dict(status="mapped",numeric_age=None,category=category or (possible[0] if len(possible)==1 else None),
        possible_categories=possible,birth_phase="post-birth",age_basis="postnatal",age_lower_years=lower,
        age_upper_years=upper,age_upper_inclusive=upper_inclusive,method="age_range",reason="Range preserved; no midpoint age inferred")


def normalize_stage(label, policy, context=None):
    value=norm(re.sub(r"\bhuman\b","",norm(label)))
    if value in MISSING_TERMS:
        return dict(status="unmapped",resolution_category="uninformative",method="uninformative",reason="stage_not_annotated")
    if policy.get("study_age_rules"):
        from .study_age import apply_rule
        decision=apply_rule(label,context,policy["study_age_rules"],duration_years(label,allow_unspecified=True))
        if decision is not None:
            return decision
    if re.search(PRENATAL,value):
        month=re.fullmatch(r"(\w+) lmp month stage",value)
        if month and month.group(1) in ORDINALS:
            number=ORDINALS[month.group(1)]
            category="fetal" if number>=4 else "embryonic" if number<=2 else None
            return dict(status="mapped",numeric_age=None,category=category,birth_phase="pre-birth",age_basis="gestational",
                possible_categories=[category] if category else ["embryonic","fetal"],method="named_prenatal_stage",reason="LMP month is a prenatal stage, not postnatal age")
        category="embryonic" if re.search(r"carnegie|embryo|blastula|organogenesis",value) else "fetal" if re.search(r"fetal|foetal",value) else None
        weeks=re.search(r"(?<![-\d.])(\d+(?:\.\d+)?)(?:st|nd|rd|th)?\s*(?:weeks?|wks?|w)\b",value)
        basis=("gestational" if re.search(r"gestational|\blmp\b",value) else "post_fertilization"
               if re.search(r"post[- ]fertili[sz]ation|post[- ]conception",value) else "prenatal_unspecified")
        duration=None
        if weeks:
            number=float(weeks.group(1))
            if not 0<number<=45:
                return dict(status="unresolved",reason="invalid_prenatal_duration")
            inferred=("embryonic" if number <= (10 if basis=="gestational" else 8) else "fetal") if basis!="prenatal_unspecified" else None
            if category and inferred and category!=inferred:
                return dict(status="unresolved",reason="contradictory_prenatal_stage")
            category=category or inferred
            duration=number*7/365.25
        if category:
            return dict(status="mapped",numeric_age=None,category=category,birth_phase="pre-birth",age_basis=basis,
                duration_years=duration,method="explicit_prenatal_stage",reason="Prenatal duration is not postnatal age")
        return dict(status="unresolved",reason="prenatal_stage_without_resolved_category")
    # Explicit age ranges and decades remain ranges, never point estimates.
    ranged=re.search(r"(\d+(?:\.\d+)?)\s*(?:-|to)\s*(\d+(?:\.\d+)?)\s*-?\s*(years?|yrs?|yo|days?|months?)\b",value)
    if ranged:
        lower,upper=float(ranged.group(1)),float(ranged.group(2))
        if lower>upper:
            return dict(status="unresolved",reason="reversed_age_range")
        units=ranged.group(3)
        factor=1/365.25 if units.startswith("d") else 1/12 if units.startswith("m") else 1
        if units.startswith("d") and not re.search(r"newborn|old|postnatal",value):
            return dict(status="mapped",numeric_age=None,category=None,age_basis="unspecified",resolution_category="age_basis_unknown",
                duration_lower_years=lower*factor,duration_upper_years=upper*factor,method="duration_range",reason="Duration range parsed; birth basis unspecified")
        return range_result(lower*factor,upper*factor,"newborn" if "newborn" in value else None)
    decade=re.fullmatch(r"(\w+) decade stage",value)
    if decade and decade.group(1) in ORDINALS:
        lower=(ORDINALS[decade.group(1)]-1)*10
        return range_result(lower,lower+10,upper_inclusive=False)
    above=re.fullmatch(r"(\d+)\s*-?\s*years?[- ]old and over(?: stage)?",value)
    if above:
        return range_result(float(above.group(1)),None)
    age=precise_age_years(value)
    if age is not None:
        return dict(status="mapped",numeric_age=age,category=age_category(age),birth_phase="post-birth",age_basis="postnatal",
            duration_years=age,method="explicit_numeric_age",reason="explicit_age_units")
    duration=duration_years(value,allow_unspecified=True)
    if duration is not None:
        return dict(status="mapped",numeric_age=None,category=None,birth_phase=None,age_basis="unspecified",duration_years=duration,
            resolution_category="age_basis_unknown",method="duration_basis_unknown",reason="Duration parsed; cannot distinguish gestational from postnatal age")
    named={norm(key):value for key,value in policy.get("development_stage",{}).get("named_categories",{}).items()}
    coarse=re.sub(r" stage$","",value)
    category=coarse if coarse in AGE_CATEGORIES else named.get(value)
    if category in AGE_CATEGORIES:
        return dict(status="mapped",numeric_age=None,category=category,birth_phase="post-birth",age_basis="postnatal",
            method="coarse_stage",reason="Coarse stage preserved without inferring an age")
    if value in {"postnatal","postnatal stage","post-birth"}:
        return dict(status="mapped",numeric_age=None,category=None,birth_phase="post-birth",age_basis="postnatal",
            method="coarse_birth_phase",reason="Birth phase does not establish age")
    return dict(status="unresolved",reason="unsupported_or_ambiguous_stage")


def validate_stage_override(entry, source_label):
    category = entry.get("selected_category") or None
    phase = entry.get("selected_birth_phase") or None
    age = entry.get("selected_numeric_age")
    if age == "":
        age = None
    if age is not None:
        if type(age) not in (float, int) or not math.isfinite(age) or age < 0:
            raise ValueError("Reviewed numeric age must be a finite, nonnegative number")
        source_age = (duration_years(source_label,allow_unspecified=True) if phase=="post-birth" else precise_age_years(source_label))
        if source_age is None or not math.isclose(age, source_age, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("Precise age cannot be inferred from a coarse or ambiguous source label")
        if phase != "post-birth":
            raise ValueError("Numeric age requires post-birth phase")
        if category and category != age_category(age):
            raise ValueError("Reviewed numeric age and category disagree")
        category = category or age_category(age)
    if category and category not in AGE_CATEGORIES:
        raise ValueError("Unknown reviewed age category")
    if phase and phase not in {"pre-birth", "post-birth"}:
        raise ValueError("Unknown reviewed birth phase")
    if category in {"embryonic", "fetal"} and phase != "pre-birth":
        raise ValueError("Prenatal categories require pre-birth phase")
    if category and category not in {"embryonic", "fetal"} and phase == "pre-birth":
        raise ValueError("Postnatal age category cannot have pre-birth phase")
    duration=duration_years(source_label,allow_unspecified=True)
    if age is None and phase=="post-birth" and duration is not None:
        age=duration
        if category and category != age_category(age):
            raise ValueError("Reviewed numeric age and category disagree")
        category=category or age_category(age)
    return dict(status="mapped", numeric_age=age, category=category, birth_phase=phase,
                duration_years=duration,age_basis="postnatal" if phase=="post-birth" else "prenatal_unspecified" if phase=="pre-birth" else "unspecified",
                method="human_review", reason=entry.get("note", "human_review"))
