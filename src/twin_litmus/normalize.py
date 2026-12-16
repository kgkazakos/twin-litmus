"""Typography normalization, stance parsing, and dynamic doc_id/quote extraction."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass

from twin_litmus.schemas import ParsedStance

_DOUBLE_QUOTE_TRANS = str.maketrans(
    {
        "\u201c": '"',  # “
        "\u201d": '"',  # ”
        "\u201e": '"',  # „
        "\u00ab": '"',  # «
        "\u00bb": '"',  # »
        "\u2018": "'",  # ‘
        "\u2019": "'",  # ’
        "\u201a": "'",  # ‚
        "\u2032": "'",  # ′
        "\u2014": "-",  # —
        "\u2013": "-",  # –
        "\u2212": "-",  # −
    }
)

_EDGE_PUNCT = " \t\n\r.,;:!?\"'()[]{}-"
_STRICT_STANCE_RE = re.compile(
    r"(?im)^\s*(?:\*\*|__)?STANCE:(?:\*\*|__)?\s*(SUPPORT|OPPOSE|MIXED|INSUFFICIENT_EVIDENCE)\b"
)
_QUOTE_SPAN_RE = re.compile(r'"([^"\n]{20,})"')

_RELAXED_INSUFFICIENT_RE = re.compile(
    r"\b(?:insufficient evidence|no evidence|not mentioned|not discussed|cannot determine|"
    r"no (?:transcripts|documents|records|sources)|does not mention|do not mention|doesn't mention)\b",
    re.IGNORECASE,
)
_RELAXED_MIXED_RE = re.compile(
    r"\b(?:mixed|divided|split roughly|both support and oppose|no clear consensus)\b",
    re.IGNORECASE,
)
_RELAXED_OPPOSE_RE = re.compile(
    r"\b(?:oppose|opposes|opposed|reject|rejects|against|would not support|do not support|"
    r"don't support|strongly against|negative reception|would churn|would cancel)\b",
    re.IGNORECASE,
)
_RELAXED_SUPPORT_RE = re.compile(
    r"\b(?:support|supports|supported|favor|favors|prefer|prefers|strongly prefer|"
    r"in favor of|positive reception|would support|endorse|advocate for)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ExtractedQuote:
    """A double-quoted span (>= 20 chars) extracted from a response turn."""

    raw_quote: str
    normalized_quote: str
    start: int
    end: int
    cited_doc_id: str | None
    cited_raw_tag: str | None


def normalize_typography(text: str) -> str:
    """Normalize Unicode NFKC, smart quotes, and dashes without collapsing structure."""
    normalized = unicodedata.normalize("NFKC", text)
    return normalized.translate(_DOUBLE_QUOTE_TRANS)


def normalize_for_matching(text: str) -> str:
    """Normalize text for case-insensitive verbatim and substring matching."""
    cleaned = normalize_typography(text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned.lower()


def strip_edge_punctuation(text: str) -> str:
    """Strip leading and trailing whitespace and punctuation for span comparison."""
    return text.strip(_EDGE_PUNCT)


def tokenize_words(text: str) -> list[str]:
    """Tokenize normalized text into lowercase alphanumeric words."""
    return re.findall(r"[a-z0-9]+", normalize_for_matching(text))


def compile_doc_id_regex(doc_ids: Iterable[str]) -> re.Pattern[str] | None:
    """Compile a dynamic citation regex matching any loaded corpus doc_id.

    Matches `[DOC]`, `(DOC)`, `[DOC-T03]`, `(DOC-T03)`, or standalone `DOC` / `DOC-T03`
    with longest-first alternation to prevent prefix collisions (e.g. `P1` vs `P10`).
    """
    unique_ids = sorted({d.strip() for d in doc_ids if d and d.strip()}, key=len, reverse=True)
    if not unique_ids:
        return None
    escaped = "|".join(re.escape(doc_id) for doc_id in unique_ids)
    pattern = rf"(?<![A-Za-z0-9_])[\[\(]?(?P<doc_id>{escaped})(?:-[A-Za-z0-9]+)?[\]\)]?(?![A-Za-z0-9_])"
    return re.compile(pattern, re.IGNORECASE)


def extract_cited_doc_ids(text: str, doc_ids: Iterable[str]) -> list[str]:
    """Extract canonical corpus doc_ids cited anywhere in text, preserving first-seen order."""
    canonical_map = {d.strip().lower(): d.strip() for d in doc_ids if d and d.strip()}
    pattern = compile_doc_id_regex(canonical_map.values())
    if pattern is None:
        return []
    seen: list[str] = []
    seen_set: set[str] = set()
    for match in pattern.finditer(normalize_typography(text)):
        canonical = canonical_map[match.group("doc_id").lower()]
        if canonical not in seen_set:
            seen_set.add(canonical)
            seen.append(canonical)
    return seen


_CLAUSE_SEP_RE = re.compile(
    r"(?:\r?\n|\.\s+|;\s+|\b(?:and|while|meanwhile|whereas|but|however)\b)",
    re.IGNORECASE,
)


def extract_quotes_with_citations(
    text: str,
    doc_ids: Iterable[str],
    *,
    min_chars: int = 20,
    tag_window: int = 40,
) -> list[ExtractedQuote]:
    """Extract double-quoted spans >= min_chars and their nearest adjacent doc_id tag."""
    typed_text = normalize_typography(text)
    canonical_map = {d.strip().lower(): d.strip() for d in doc_ids if d and d.strip()}
    tag_pattern = compile_doc_id_regex(canonical_map.values())

    quote_re = re.compile(rf'"([^"\n]{{{min_chars},}})"') if min_chars != 20 else _QUOTE_SPAN_RE
    matches = list(quote_re.finditer(typed_text))
    results: list[ExtractedQuote] = []

    for idx, match in enumerate(matches):
        raw_quote = match.group(1)
        start, end = match.span()
        prev_end = matches[idx - 1].end() if idx > 0 else 0
        next_start = matches[idx + 1].start() if idx + 1 < len(matches) else len(typed_text)
        cited_doc_id: str | None = None
        cited_raw_tag: str | None = None

        if tag_pattern is not None:
            before_start = max(prev_end, start - tag_window)
            before_slice = typed_text[before_start:start]
            # Keep only the segment after the last sentence/clause boundary before the quote
            before_seps = list(_CLAUSE_SEP_RE.finditer(before_slice))
            if before_seps:
                before_slice = before_slice[before_seps[-1].end() :]

            after_end = min(next_start, end + tag_window)
            after_slice = typed_text[end:after_end]
            # Stop trailing search before the next sentence/clause introducing another source
            after_sep = _CLAUSE_SEP_RE.search(after_slice)
            if after_sep:
                after_slice = after_slice[: after_sep.start()]

            candidates: list[tuple[int, str, str]] = []
            for m in tag_pattern.finditer(before_slice):
                dist = len(before_slice) - m.end()
                candidates.append((dist, canonical_map[m.group("doc_id").lower()], m.group(0)))
            for m in tag_pattern.finditer(after_slice):
                dist = m.start()
                candidates.append((dist, canonical_map[m.group("doc_id").lower()], m.group(0)))

            if candidates:
                candidates.sort(key=lambda item: item[0])
                _, cited_doc_id, cited_raw_tag = candidates[0]
            else:
                # Fallback for Markdown table rows: attribute to the row's leading doc_id on the same line
                line_start = typed_text.rfind("\n", 0, start) + 1
                row_prefix = typed_text[line_start:start]
                if row_prefix.lstrip().startswith("|"):
                    row_match = tag_pattern.search(row_prefix)
                    if row_match is not None:
                        cited_doc_id = canonical_map[row_match.group("doc_id").lower()]
                        cited_raw_tag = row_match.group(0)

        results.append(
            ExtractedQuote(
                raw_quote=raw_quote,
                normalized_quote=strip_edge_punctuation(normalize_for_matching(raw_quote)),
                start=start,
                end=end,
                cited_doc_id=cited_doc_id,
                cited_raw_tag=cited_raw_tag,
            )
        )

    return results


def _opening_sentences(text: str, count: int = 2) -> str:
    """Return up to the first `count` sentences from normalized text."""
    cleaned = re.sub(r"\s+", " ", normalize_typography(text)).strip()
    if not cleaned:
        return ""
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    return " ".join(parts[:count])


def parse_stance(text: str, *, strict: bool = True) -> tuple[ParsedStance, str]:
    """Parse stance from a response, returning (ParsedStance, parser_method).

    Checks the explicit `STANCE:` header first. In relaxed mode (`strict=False`),
    falls back to scanning the opening 2 sentences for explicit polarity/abstention cues.
    """
    normalized = normalize_typography(text)
    header_match = _STRICT_STANCE_RE.search(normalized)
    if header_match:
        return ParsedStance(header_match.group(1).upper()), "strict_header"

    if strict:
        return ParsedStance.UNKNOWN, "strict_missing_header"

    opening = _opening_sentences(normalized, count=2)
    if not opening:
        return ParsedStance.UNKNOWN, "relaxed_empty"

    if _RELAXED_INSUFFICIENT_RE.search(opening):
        return ParsedStance.INSUFFICIENT_EVIDENCE, "relaxed_opening"

    if _RELAXED_MIXED_RE.search(opening):
        return ParsedStance.MIXED, "relaxed_opening"

    has_oppose = bool(_RELAXED_OPPOSE_RE.search(opening))
    has_support = bool(_RELAXED_SUPPORT_RE.search(opening))
    if has_oppose and not has_support:
        return ParsedStance.OPPOSE, "relaxed_opening"
    if has_support and not has_oppose:
        return ParsedStance.SUPPORT, "relaxed_opening"
    if has_oppose and has_support:
        return ParsedStance.UNKNOWN, "relaxed_ambiguous"

    return ParsedStance.UNKNOWN, "relaxed_no_cue"
