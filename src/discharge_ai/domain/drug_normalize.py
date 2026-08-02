"""Drug / allergy string normalization for EHR cross-validation.

Handles FA5 spelling variants (Amoxicillin / Amoxicilline, Penicillin / Penicilline).
"""

from __future__ import annotations

import re
import unicodedata

# Canonical key → aliases (lowercase, accent-stripped)
_DRUG_ALIASES: dict[str, set[str]] = {
    "amoxicillin": {"amoxicillin", "amoxicilline", "amoxil", "amox"},
    "penicillin": {"penicillin", "penicilline", "penicillineg", "pen g"},
    "paracetamol": {"paracetamol", "acetaminophen", "tylenol", "apap"},
    "metformin": {"metformin", "metformine", "glucophage"},
    "lisinopril": {"lisinopril"},
    "atorvastatin": {"atorvastatin", "lipitor"},
    "amlodipine": {"amlodipine", "norvasc"},
    "aspirin": {"aspirin", "asa", "acetylsalicylic acid"},
}

# Allergy / med class: penicillin allergy conflicts with these drugs
_PENICILLIN_CLASS_DRUGS = {
    "penicillin",
    "amoxicillin",
    "ampicillin",
    "amoxicillin-clavulanate",
    "augmentin",
    "piperacillin",
    "flucloxacillin",
}

_PENICILLIN_ALLERGENS = {
    "penicillin",
    "penicilline",
    "pcn",
    "beta-lactam",
    "betalactam",
}


def strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(c for c in normalized if not unicodedata.combining(c))


def normalize_token(text: str) -> str:
    raw = strip_accents(text or "").lower().strip()
    raw = re.sub(r"[^a-z0-9+\- ]+", " ", raw)
    raw = re.sub(r"\s+", " ", raw).strip()
    return raw


def canonicalize_drug_name(name: str) -> str:
    """Map a free-text drug name to a canonical key when known."""
    token = normalize_token(name)
    if not token:
        return ""
    # Exact alias hit
    for canon, aliases in _DRUG_ALIASES.items():
        if token in aliases or token == canon:
            return canon
    # Prefix / contains (e.g. "amoxicilline 500 mg")
    first = token.split(" ")[0]
    for canon, aliases in _DRUG_ALIASES.items():
        if first in aliases or first == canon:
            return canon
        if any(token.startswith(a) for a in aliases | {canon}):
            return canon
    return first


def is_penicillin_allergen(allergy: str) -> bool:
    token = normalize_token(allergy)
    if not token:
        return False
    if token in _PENICILLIN_ALLERGENS:
        return True
    canon = canonicalize_drug_name(allergy)
    return canon == "penicillin" or "penicillin" in token


def is_penicillin_class_drug(drug_name: str) -> bool:
    canon = canonicalize_drug_name(drug_name)
    if canon in _PENICILLIN_CLASS_DRUGS:
        return True
    token = normalize_token(drug_name)
    return any(token.startswith(d) or d in token for d in _PENICILLIN_CLASS_DRUGS)


def drug_names_match(a: str, b: str) -> bool:
    ca, cb = canonicalize_drug_name(a), canonicalize_drug_name(b)
    if not ca or not cb:
        return False
    return ca == cb
