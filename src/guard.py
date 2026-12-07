from dataclasses import dataclass
import re
from typing import Any

from src.config import LOW_CONFIDENCE_THRESHOLD, SIMILARITY_THRESHOLD

KNOWN_ANIMAL_SPECIES = {
    "fox",
    "wolf",
    "coyote",
    "dog",
    "cat",
    "bear",
    "deer",
    "lion",
    "tiger",
    "leopard",
    "cheetah",
    "elephant",
    "giraffe",
    "zebra",
    "horse",
    "cow",
    "sheep",
    "goat",
    "rabbit",
    "hare",
    "squirrel",
    "raccoon",
    "badger",
    "otter",
    "beaver",
    "hedgehog",
    "panda",
    "monkey",
    "chimpanzee",
    "gorilla",
}

SUBJECT_ALIASES = {
    "red fox": "red fox",
    "red foxes": "red fox",
    "red_fox": "red fox",
    "fox": "red fox",
    "foxes": "red fox",
    "wolf": "wolf",
    "wolves": "wolf",
    "cat": "cat",
    "cats": "cat",
    "dog": "dog",
    "dogs": "dog",
}
MATCHABLE_ANIMAL_SUBJECTS = {"red fox", "wolf", "cat", "dog"}


@dataclass(frozen=True)
class GuardResult:
    accepted: bool
    rejection_reason: str | None = None
    explanation: str | None = None


def normalize_category(category: str | None) -> str:
    if not category:
        return ""
    cat = re.sub(r"[_-]+", " ", category.strip().casefold())
    cat = re.sub(r"\s+", " ", cat)
    if cat in SUBJECT_ALIASES:
        return SUBJECT_ALIASES[cat]
    if cat == "places":
        return "place"
    return cat


def normalize_subject(subject: str | None) -> str:
    if not subject:
        return ""
    normalized = re.sub(r"[_-]+", " ", subject.strip().casefold())
    normalized = re.sub(r"\s+", " ", normalized)
    return SUBJECT_ALIASES.get(normalized, normalized)


def detect_species(text: str) -> str | None:
    text_lower = re.sub(r"[_-]+", " ", text.casefold())
    aliases = set(KNOWN_ANIMAL_SPECIES) | set(SUBJECT_ALIASES)
    for alias in sorted(aliases, key=len, reverse=True):
        if re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", text_lower):
            return SUBJECT_ALIASES.get(alias, alias)
    return None


def extract_target_info(target: Any) -> tuple[str | None, str | None, dict[str, Any], str]:
    """
    Extracts (category, subject, attributes, full_text) from target.
    Target can be an Image, a Post, a dict, or a plain string.
    """
    if target is None:
        return None, None, {}, ""

    if isinstance(target, str):
        text = target.strip()
        sp = detect_species(text)
        cat = "animals" if sp else None
        return cat, sp or text, {}, text

    if isinstance(target, dict):
        cat = target.get("category")
        sub = target.get("subject") or target.get("query")
        attrs = target.get("attributes", {})
        if not isinstance(attrs, dict):
            attrs = {}
        text = str(target.get("content") or target.get("query") or sub or "")
        if not sub and text:
            sub = detect_species(text) or text
        if not cat and sub:
            if detect_species(str(sub)):
                cat = "animals"
        return cat, sub, attrs, text

    # Check if target is a Post (has title and content)
    if hasattr(target, "title") and hasattr(target, "content"):
        title = str(getattr(target, "title", "") or "")
        content = str(getattr(target, "content", "") or "")
        full_text = f"{title} {content}".strip()
        sp = detect_species(full_text)
        cat = "animals" if sp else None
        sub = sp or (title if title else None)
        return cat, sub, {}, full_text

    # Target is an Image or similar object
    cat = getattr(target, "category", None)
    sub = getattr(target, "subject", None)
    attrs = getattr(target, "attributes", {}) or {}
    if not isinstance(attrs, dict):
        attrs = {}
    caption = getattr(target, "caption", "") or ""
    full_text = f"{sub or ''} {caption}".strip()
    return cat, sub, attrs, full_text


def evaluate_match_guard(
    target: Any,
    candidate: Any = None,
    similarity: float = 0.0,
    *,
    candidate_category: str | None = None,
    candidate_subject: str | None = None,
    candidate_caption: str | None = None,
    candidate_attributes: Any = None,
    candidate_confidence: float | None = None,
    candidate_status: str | None = None,
) -> GuardResult:
    """
    Evaluates semantic compatibility using structured metadata.
    Preserves vector similarity score while verifying categorical,
    species, subject, metadata, and confidence constraints.
    """
    # Resolve candidate fields from object if provided
    if candidate is not None:
        if candidate_category is None:
            candidate_category = (
                candidate.get("category")
                if isinstance(candidate, dict)
                else getattr(candidate, "category", None)
            )
        if candidate_subject is None:
            candidate_subject = (
                candidate.get("subject")
                if isinstance(candidate, dict)
                else getattr(candidate, "subject", None)
            )
        if candidate_caption is None:
            candidate_caption = (
                candidate.get("caption")
                if isinstance(candidate, dict)
                else getattr(candidate, "caption", None)
            )
        if candidate_attributes is None:
            candidate_attributes = (
                candidate.get("attributes")
                if isinstance(candidate, dict)
                else getattr(candidate, "attributes", None)
            )
        if candidate_confidence is None:
            candidate_confidence = (
                candidate.get("confidence")
                if isinstance(candidate, dict)
                else getattr(candidate, "confidence", None)
            )
        if candidate_status is None:
            candidate_status = (
                candidate.get("status")
                if isinstance(candidate, dict)
                else getattr(candidate, "status", None)
            )

    # 1. Candidate status check
    if candidate_status is not None and candidate_status not in {
        "completed",
        "processed",
    }:
        reason = f"Candidate status is '{candidate_status}', expected 'completed'"
        return GuardResult(accepted=False, rejection_reason=reason, explanation=reason)

    # 2. Candidate confidence check
    if candidate_confidence is not None:
        if candidate_confidence < LOW_CONFIDENCE_THRESHOLD:
            reason = (
                f"Low confidence classification: confidence {candidate_confidence:.2f} "
                f"is below threshold {LOW_CONFIDENCE_THRESHOLD:.2f}"
            )
            return GuardResult(accepted=False, rejection_reason=reason, explanation=reason)

    # 3. Missing metadata checks
    if candidate_subject is None or not str(candidate_subject).strip():
        reason = "Missing metadata: candidate subject is missing"
        return GuardResult(accepted=False, rejection_reason=reason, explanation=reason)

    if candidate_category is None or not str(candidate_category).strip():
        reason = "Missing metadata: candidate category is missing"
        return GuardResult(accepted=False, rejection_reason=reason, explanation=reason)

    if candidate_caption is None or not str(candidate_caption).strip():
        reason = "Missing metadata: candidate caption is missing"
        return GuardResult(accepted=False, rejection_reason=reason, explanation=reason)

    if candidate_attributes is None:
        reason = "Missing metadata: candidate attributes are missing"
        return GuardResult(accepted=False, rejection_reason=reason, explanation=reason)

    # 4. Unknown / unsupported metadata check
    if not isinstance(candidate_attributes, dict):
        reason = "Unsupported metadata: visual attributes must be a key-value mapping"
        return GuardResult(accepted=False, rejection_reason=reason, explanation=reason)

    for attr_name, attr_val in candidate_attributes.items():
        if not isinstance(attr_name, str) or not attr_name.strip():
            reason = "Unsupported metadata: attribute names must be non-empty strings"
            return GuardResult(accepted=False, rejection_reason=reason, explanation=reason)
        if not isinstance(attr_val, (str, int, float, bool)):
            reason = (
                f"Unsupported metadata: attribute value for '{attr_name}' "
                f"is of unsupported type '{type(attr_val).__name__}'"
            )
            return GuardResult(accepted=False, rejection_reason=reason, explanation=reason)

    # 5. Borderline / Low similarity check
    if similarity < SIMILARITY_THRESHOLD:
        reason = (
            f"Similarity {similarity:.6g} is below the minimum "
            f"{SIMILARITY_THRESHOLD:.3f}."
        )
        return GuardResult(accepted=False, rejection_reason=reason, explanation=reason)

    # Extract target properties
    target_category, target_subject, target_attributes, target_text = extract_target_info(
        target
    )

    norm_target_cat = normalize_category(target_category)
    norm_cand_cat = normalize_category(candidate_category)

    cand_sub_str = str(candidate_subject).strip()
    cand_species_attr = ""
    for k, v in candidate_attributes.items():
        if k.casefold() in ("species", "animal", "breed"):
            cand_species_attr = str(v).strip()
            break

    target_detected_sp = (
        detect_species(str(target_subject))
        if target_subject
        else None
    ) or detect_species(target_text)
    if target_detected_sp is None:
        target_detected_sp = normalize_subject(str(target_category or "")) or None

    candidate_detected_sp = (
        detect_species(cand_sub_str)
        or detect_species(cand_species_attr)
        or detect_species(str(candidate_caption or ""))
    )
    if candidate_detected_sp is None:
        candidate_detected_sp = normalize_subject(cand_sub_str) or None
    if candidate_detected_sp is None:
        candidate_detected_sp = normalize_category(candidate_category) or None

    if (
        target_detected_sp in MATCHABLE_ANIMAL_SUBJECTS
        and candidate_detected_sp in MATCHABLE_ANIMAL_SUBJECTS
        and target_detected_sp != candidate_detected_sp
    ):
        expected_animal = target_detected_sp.removeprefix("red ")
        detected_animal = candidate_detected_sp.removeprefix("red ")
        reason = (
            f"Animal category mismatch: expected {expected_animal}, "
            f"detected {detected_animal}."
        )
        return GuardResult(accepted=False, rejection_reason=reason, explanation=reason)

    if (
        norm_target_cat
        and norm_cand_cat
        and norm_target_cat != norm_cand_cat
        and not (
            target_detected_sp in MATCHABLE_ANIMAL_SUBJECTS
            and candidate_detected_sp in MATCHABLE_ANIMAL_SUBJECTS
        )
    ):
        reason = (
            f"Category mismatch: expected '{target_category}', "
            f"detected '{candidate_category}'."
        )
        return GuardResult(accepted=False, rejection_reason=reason, explanation=reason)

    # 7. Non-animal subject mismatch check
    if target_subject and target_detected_sp not in MATCHABLE_ANIMAL_SUBJECTS:
        target_name = normalize_subject(str(target_subject))
        candidate_name = normalize_subject(cand_sub_str)
        if target_name and candidate_name and target_name != candidate_name:
            target_words = set(target_name.split())
            candidate_words = set(candidate_name.split())
            if not target_words.intersection(candidate_words):
                reason = (
                    f"Subject mismatch: expected {target_name}, "
                    f"detected {candidate_name}."
                )
                return GuardResult(
                    accepted=False, rejection_reason=reason, explanation=reason
                )

    # 8. Incompatible metadata / attribute tags check
    if target_attributes and isinstance(target_attributes, dict):
        for tgt_key, tgt_val in target_attributes.items():
            tgt_k_norm = tgt_key.strip().casefold()
            for cand_k, cand_v in candidate_attributes.items():
                if cand_k.strip().casefold() == tgt_k_norm:
                    if str(tgt_val).strip().casefold() != str(cand_v).strip().casefold():
                        reason = (
                            f"Metadata attribute mismatch: '{tgt_key}' expected "
                            f"'{tgt_val}', detected '{cand_v}'"
                        )
                        return GuardResult(
                            accepted=False,
                            rejection_reason=reason,
                            explanation=reason,
                        )

    # 9. All guard rules passed: accepted match
    conf_str = f"{candidate_confidence:.2f}" if candidate_confidence is not None else "N/A"
    explanation = (
        f"Candidate accepted: subject and category compatible with high confidence "
        f"({conf_str}) and similarity ({similarity:.4f})"
    )
    return GuardResult(accepted=True, rejection_reason=None, explanation=explanation)


def check_match(target: Any, candidate: Any, similarity: float) -> tuple[bool, str]:
    """
    Standard matching strategy guard interface:
    Returns (passed: bool, reason: str).
    """
    result = evaluate_match_guard(target, candidate, similarity)
    if result.accepted:
        return True, result.explanation or "Subject and category match"
    return False, result.rejection_reason or "Rejected by mismatch guard"
