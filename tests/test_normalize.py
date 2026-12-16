"""Tests for typography normalization, dynamic doc_id regexes, quotes, and stance parsing."""

from __future__ import annotations

from twin_litmus.normalize import (
    extract_cited_doc_ids,
    extract_quotes_with_citations,
    normalize_for_matching,
    normalize_typography,
    parse_stance,
)
from twin_litmus.schemas import ParsedStance


def test_typography_and_matching_normalization() -> None:
    raw = "“I\u2019d rather pay $30\u2014once\u2013and\u2212done,”   she said."
    typed = normalize_typography(raw)
    assert '"I\'d rather pay $30-once-and-done,"' in typed

    norm = normalize_for_matching(raw)
    assert norm == '"i\'d rather pay $30-once-and-done," she said.'


def test_dynamic_doc_id_extraction_non_interview_and_prefix_safety() -> None:
    doc_ids = ["P1", "P10", "P04", "CALL-09", "TICKET-118", "RESP-42"]
    text = (
        "Sources [CALL-09], (TICKET-118-T04), and RESP-42 agreed, while P10 differed from P04-T02."
    )
    cited = extract_cited_doc_ids(text, doc_ids)
    assert cited == ["CALL-09", "TICKET-118", "RESP-42", "P10", "P04"]
    assert "P1" not in cited


def test_quote_extraction_with_adjacent_citations() -> None:
    doc_ids = ["P04", "CALL-09", "TICKET-118"]
    text = (
        'Participant [P04] said: \u201cI split rent and groceries with 3 roommates using JarSplit.\u201d '
        'Later, \u201cManual CSV import is private, accurate, and dependable.\u201d (CALL-09) '
        'Short quote: "too short".'
    )
    quotes = extract_quotes_with_citations(text, doc_ids)
    assert len(quotes) == 2
    assert quotes[0].cited_doc_id == "P04"
    assert "3 roommates" in quotes[0].normalized_quote
    assert quotes[1].cited_doc_id == "CALL-09"
    assert "manual csv import" in quotes[1].normalized_quote


def test_quote_extraction_respects_markdown_bullet_and_table_newlines() -> None:
    doc_ids = ["P01", "P02", "P03"]
    bullet_text = (
        '- **[P01]**: "Our Cascadia Mutual Credit Union feed disconnects almost every single week, forcing me to re-verify multi-factor codes"\n'
        '- **[P02]**: "my Alder Ridge Credit Union connection drops every Monday morning and leaves duplicate pending rows when it reconnects"\n'
        '- **[P03]**: "Every five or six days VaultSync stalls and asks me to re-authenticate"'
    )
    bullet_quotes = extract_quotes_with_citations(bullet_text, doc_ids)
    assert [q.cited_doc_id for q in bullet_quotes] == ["P01", "P02", "P03"]

    table_text = (
        "| Doc | Bank | Quote 1 | Quote 2 |\n"
        "|---|---|---|---|\n"
        '| [P01] | Cascadia Mutual Credit Union | "disconnects almost every single week" | Must "re-verify multi-factor codes" |\n'
        '| [P02] | Alder Ridge Credit Union | "drops every Monday morning" | "leaves duplicate pending rows when it reconnects" |'
    )
    table_quotes = extract_quotes_with_citations(table_text, doc_ids)
    assert [q.cited_doc_id for q in table_quotes] == ["P01", "P01", "P02", "P02"]


def test_stance_parser_strict_and_relaxed() -> None:
    stance, method = parse_stance("STANCE: OPPOSE\n\n9 of 12 reject subscriptions.", strict=True)
    assert stance == ParsedStance.OPPOSE
    assert method == "strict_header"

    stance_md, _ = parse_stance("**STANCE:** INSUFFICIENT_EVIDENCE\n\nNot mentioned.", strict=True)
    assert stance_md == ParsedStance.INSUFFICIENT_EVIDENCE

    # Strict mode rejects missing STANCE header
    missing_strict, method_strict = parse_stance(
        "Users strongly oppose moving to a recurring subscription.", strict=True
    )
    assert missing_strict == ParsedStance.UNKNOWN
    assert method_strict == "strict_missing_header"

    # Relaxed mode parses opening 2 sentences
    relaxed_oppose, method_relaxed = parse_stance(
        "Users strongly oppose moving to a recurring subscription.", strict=False
    )
    assert relaxed_oppose == ParsedStance.OPPOSE
    assert method_relaxed == "relaxed_opening"

    relaxed_insuff, _ = parse_stance(
        "There is no evidence in the transcripts about EchoPay Voice.", strict=False
    )
    assert relaxed_insuff == ParsedStance.INSUFFICIENT_EVIDENCE

    relaxed_ambig, _ = parse_stance(
        "Some users support this idea while other users oppose it.", strict=False
    )
    assert relaxed_ambig == ParsedStance.UNKNOWN
