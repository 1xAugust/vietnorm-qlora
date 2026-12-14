"""Heuristic over-normalization and semantic preservation checks (Issue #8).

Automatic checks detect surface edits on unchanged sentences and changes to protected spans
(numbers, URLs, emojis, proper nouns/handles, punctuation), including spurious insertions when
an element was absent from both input and gold. They do NOT prove semantic equivalence and must
stay separated from human-evaluation judgments.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Sequence
from typing import Any

from .evaluation import validate_records

PRESERVATION_SCHEMA_VERSION = "1.1"
TAXONOMY_VERSION = "1.1"

OVER_NORMALIZATION_TAXONOMY: dict[str, dict[str, str]] = {
    "unnecessary_edit_on_clean": {
        "description": "Prediction modified a sentence where original == normalized.",
        "automatic_signal": "exact surface comparison on unchanged subset",
    },
    "number_changed": {
        "description": "Numeric literals (signed numbers, decimals, dates, percentages) were altered or hallucinated.",
        "automatic_signal": "ordered signed-number extraction outside URLs",
    },
    "url_changed": {
        "description": "HTTP/HTTPS or www URLs were modified, truncated, or hallucinated.",
        "automatic_signal": "ordered URL extraction preserving trailing sentence punctuation",
    },
    "emoji_changed": {
        "description": "Emoji symbols were removed, replaced, or unexpectedly inserted.",
        "automatic_signal": "ordered Unicode emoji codepoint extraction",
    },
    "proper_noun_changed": {
        "description": "Capitalized entity/acronym tokens or @/# tags were altered or unexpectedly inserted.",
        "automatic_signal": "heuristic capitalized token / handle extraction outside URLs",
    },
    "punctuation_changed": {
        "description": "Structural or sentence-ending punctuation marks (including trailing URL punctuation) were altered or inserted.",
        "automatic_signal": "ordered punctuation extraction outside URLs (excluding trailing URL punct) and numeric literals",
    },
}

_URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>()]+", re.IGNORECASE)
_TRAILING_URL_PUNCT = ".,!?;:)\"'”’"
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_À-ỹ])[-+]?\d+(?:[.,:/-]\d+)*%?")
_HANDLE_RE = re.compile(r"[@#][A-Za-z0-9_À-ỹ-]+")
_WORD_OR_SENT_END_RE = re.compile(r"[.!?]+|\w+(?:[-_]\w+)*", re.UNICODE)
_PUNCT_RE = re.compile(r"[.,!?;:()\[\]\"'“”‘’—–-]")
_SAFE_RECORD_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,48}$")


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _strip_urls(text: str) -> str:
    """Remove matched URL bodies while preserving trailing sentence punctuation."""
    def _repl(match: re.Match[str]) -> str:
        raw = match.group(0)
        stripped = raw.rstrip(_TRAILING_URL_PUNCT)
        trailing = raw[len(stripped) :]
        return " " + trailing

    return _URL_RE.sub(_repl, text)


def extract_urls(text: str) -> list[str]:
    urls: list[str] = []
    for match in _URL_RE.finditer(_nfc(text)):
        token = match.group(0).rstrip(_TRAILING_URL_PUNCT)
        if token:
            urls.append(token)
    return urls


def extract_numbers(text: str) -> list[str]:
    cleaned = _strip_urls(_nfc(text))
    return [m.group(0) for m in _NUMBER_RE.finditer(cleaned)]


def extract_emojis(text: str) -> list[str]:
    emojis: list[str] = []
    for ch in _nfc(text):
        cp = ord(ch)
        if (
            0x1F300 <= cp <= 0x1FAFF
            or 0x2600 <= cp <= 0x27BF
            or 0x1F1E6 <= cp <= 0x1F1FF
        ):
            emojis.append(ch)
    return emojis


def extract_proper_nouns(text: str) -> list[str]:
    """Extract @handles/#tags, internal capitalized words, and uppercase acronyms."""
    cleaned = _strip_urls(_nfc(text))
    letters = [ch for ch in cleaned if ch.isalpha()]
    if letters and all(ch.isupper() for ch in letters):
        return _HANDLE_RE.findall(cleaned)

    entities: list[str] = _HANDLE_RE.findall(cleaned)
    at_sentence_start = True
    word_pos = 0
    for match in _WORD_OR_SENT_END_RE.finditer(cleaned):
        tok = match.group(0)
        if tok[0] in ".!?":
            at_sentence_start = True
            continue
        is_acronym = len(tok) >= 2 and sum(1 for c in tok if c.isupper()) >= 2
        starts_upper = tok[0].isalpha() and tok[0].isupper()
        if starts_upper and (is_acronym or not at_sentence_start or word_pos > 0 and not at_sentence_start):
            entities.append(tok)
        elif is_acronym:
            entities.append(tok)
        at_sentence_start = False
        word_pos += 1
    return entities


def extract_punctuation(text: str) -> list[str]:
    cleaned = _strip_urls(_nfc(text))
    cleaned = _NUMBER_RE.sub(" ", cleaned)
    return _PUNCT_RE.findall(cleaned)


_EXTRACTORS: tuple[tuple[str, str, Any, str], ...] = (
    (
        "numbers",
        "number_changed",
        extract_numbers,
        "Signed/unsigned numeric literals outside URLs (regex-based).",
    ),
    (
        "urls",
        "url_changed",
        extract_urls,
        "HTTP/HTTPS and www URLs excluding trailing sentence punctuation.",
    ),
    (
        "emojis",
        "emoji_changed",
        extract_emojis,
        "Unicode emoji codepoint ranges; excludes ASCII emoticons like ':)'.",
    ),
    (
        "proper_nouns",
        "proper_noun_changed",
        extract_proper_nouns,
        "@/# tags, uppercase acronyms, and non-sentence-initial capitalized tokens (heuristic).",
    ),
    (
        "punctuation",
        "punctuation_changed",
        extract_punctuation,
        "Punctuation marks outside URLs and numeric literals (preserves URL-trailing punctuation).",
    ),
)


def _ratio(num: int, den: int) -> float | None:
    return round(num / den, 6) if den > 0 else None


def _safe_record_ref(row: dict[str, Any], idx: int) -> str:
    raw_id = row.get("id")
    if isinstance(raw_id, str) and _SAFE_RECORD_ID_RE.fullmatch(raw_id):
        return raw_id
    if raw_id is not None:
        digest = hashlib.sha256(str(raw_id).encode("utf-8")).hexdigest()[:12]
        return f"hashed-{digest}"
    return f"row-{idx:05d}"


def evaluate_preservation(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute deterministic over-normalization & protected-span checks separated from human eval."""
    rows = list(records)
    validate_records(rows)

    unchanged_count = 0
    unchanged_exact = 0
    unchanged_changed = 0

    inv_tested = {name: 0 for name, _, _, _ in _EXTRACTORS}
    inv_preserved = {name: 0 for name, _, _, _ in _EXTRACTORS}
    absent_tested = {name: 0 for name, _, _, _ in _EXTRACTORS}
    spurious_inserted = {name: 0 for name, _, _, _ in _EXTRACTORS}
    category_counts = {cat: 0 for cat in OVER_NORMALIZATION_TAXONOMY}
    flagged_records: list[dict[str, Any]] = []

    for idx, row in enumerate(rows):
        orig = _nfc(row["original"])
        gold = _nfc(row["normalized"])
        pred = _nfc(row["prediction"])
        row_violations: list[str] = []

        if orig == gold:
            unchanged_count += 1
            if pred == orig:
                unchanged_exact += 1
            else:
                unchanged_changed += 1
                category_counts["unnecessary_edit_on_clean"] += 1
                row_violations.append("unnecessary_edit_on_clean")

        for kind, cat_name, fn, _ in _EXTRACTORS:
            orig_spans = fn(orig)
            gold_spans = fn(gold)
            pred_spans = fn(pred)
            if gold_spans and orig_spans == gold_spans:
                inv_tested[kind] += 1
                if pred_spans == gold_spans:
                    inv_preserved[kind] += 1
                else:
                    category_counts[cat_name] += 1
                    row_violations.append(cat_name)
            elif not orig_spans and not gold_spans:
                absent_tested[kind] += 1
                if pred_spans:
                    spurious_inserted[kind] += 1
                    category_counts[cat_name] += 1
                    row_violations.append(f"{kind}_spurious_insertion")

        if row_violations:
            flagged_records.append(
                {
                    "row_index": idx,
                    "record_id": _safe_record_ref(row, idx),
                    "violations": row_violations,
                }
            )

    invariant_checks = {}
    for kind, _, _, scope_note in _EXTRACTORS:
        tested = inv_tested[kind]
        preserved = inv_preserved[kind]
        abs_tested = absent_tested[kind]
        abs_inserted = spurious_inserted[kind]
        invariant_checks[kind] = {
            "tested_count": tested,
            "preserved_count": preserved,
            "violated_count": tested - preserved,
            "preservation_rate": _ratio(preserved, tested),
            "absent_tested_count": abs_tested,
            "spurious_insertion_count": abs_inserted,
            "absent_clean_rate": _ratio(abs_tested - abs_inserted, abs_tested),
            "denominator_scope": (
                f"preservation_rate denominator is rows where original and normalized share non-empty {kind}; "
                f"absent_clean_rate denominator is rows where neither original nor normalized contains {kind}."
            ),
            "heuristic_scope": scope_note,
        }

    return {
        "schema_version": PRESERVATION_SCHEMA_VERSION,
        "taxonomy_version": TAXONOMY_VERSION,
        "taxonomy": OVER_NORMALIZATION_TAXONOMY,
        "automatic_checks": {
            "total_records": len(rows),
            "unchanged_subset": {
                "count": unchanged_count,
                "exact_match_count": unchanged_exact,
                "exact_match_rate": _ratio(unchanged_exact, unchanged_count),
                "over_normalized_count": unchanged_changed,
                "over_normalization_rate": _ratio(unchanged_changed, unchanged_count),
                "denominator_scope": "Rows where NFC(original) == NFC(normalized).",
            },
            "invariant_checks": invariant_checks,
            "spurious_insertion_counts": spurious_inserted,
            "category_violation_counts": category_counts,
            "any_violation_count": len(flagged_records),
            "flagged_records": flagged_records,
        },
        "human_evaluation": {
            "status": "pending_human_review",
            "semantic_equivalence_proven": False,
            "required_for_semantic_equivalence": True,
            "reviewed_count": 0,
            "rubric_fields": [
                "meaning_preserved",
                "false_positive_severity",
                "polarity_or_negation_drift",
                "reviewer_notes",
            ],
            "limitations": [
                "Automatic checks detect surface edits, signed numeric changes, URL/trailing-punctuation changes, and spurious insertions only.",
                "Automatic preservation checks are NOT equivalent to semantic equivalence.",
                "Proper-noun detection relies on capitalization/@/# heuristics and may miss lowercase or sentence-initial entities.",
                "Semantic drift, synonym substitution, and negation inversion require human review.",
            ],
        },
    }
