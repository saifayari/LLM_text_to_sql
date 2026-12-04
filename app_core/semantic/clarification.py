"""Deterministic ambiguity detection and clarification handling.

The clarification layer is intentionally model-free. It checks the question
against human-authored ambiguity rules, reports unresolved interpretations and
turns a user's selection into a compact context block for the SQL prompt.

It does not execute SQL, alter guardrails or silently choose an interpretation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from app_core.semantic.metadata import (
    AmbiguityOption,
    AmbiguityRule,
    BusinessDefinition,
    SemanticMetadata,
    empty_metadata,
    normalize_term,
)

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


@dataclass(frozen=True)
class ClarificationOption:
    """One selectable interpretation of an ambiguous question."""

    label: str
    definition: str
    resolved_definition: BusinessDefinition | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form."""
        return {
            "label": self.label,
            "definition": self.definition,
            "resolved_definition": (
                self.resolved_definition.to_dict()
                if self.resolved_definition is not None
                else None
            ),
        }


@dataclass(frozen=True)
class ClarificationRequest:
    """One ambiguity found in a question."""

    rule: str
    matched_term: str
    question: str
    options: tuple[ClarificationOption, ...] = ()
    requires_definition: bool = True
    resolved_option: ClarificationOption | None = None
    warnings: tuple[str, ...] = ()

    @property
    def needs_clarification(self) -> bool:
        """True when the user has not already supplied a documented meaning."""
        return self.resolved_option is None

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form."""
        return {
            "rule": self.rule,
            "matched_term": self.matched_term,
            "question": self.question,
            "options": [option.to_dict() for option in self.options],
            "requires_definition": self.requires_definition,
            "resolved_option": (
                self.resolved_option.to_dict()
                if self.resolved_option is not None
                else None
            ),
            "needs_clarification": self.needs_clarification,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class ClarificationResult:
    """All clarification requests found in one question."""

    question: str
    requests: tuple[ClarificationRequest, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def needs_clarification(self) -> bool:
        """True when at least one ambiguity has no documented interpretation."""
        return any(request.needs_clarification for request in self.requests)

    @property
    def first_unresolved(self) -> ClarificationRequest | None:
        """First unresolved request, suitable for a single clarification card."""
        for request in self.requests:
            if request.needs_clarification:
                return request
        return None

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form."""
        return {
            "question": self.question,
            "requests": [request.to_dict() for request in self.requests],
            "needs_clarification": self.needs_clarification,
            "first_unresolved": (
                self.first_unresolved.to_dict()
                if self.first_unresolved is not None
                else None
            ),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class ClarificationResolution:
    """A selected interpretation and the context it contributes."""

    question: str
    request: ClarificationRequest
    option: ClarificationOption
    context: str

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form."""
        return {
            "question": self.question,
            "request": self.request.to_dict(),
            "option": self.option.to_dict(),
            "context": self.context,
        }


def _tokens(text: str) -> tuple[str, ...]:
    return tuple(token for token in _TOKEN_RE.findall((text or "").lower()) if token)


def _token_key(token: str) -> str:
    if len(token) > 3 and token.endswith("s"):
        return token[:-1]
    return token


def _phrase_in(question: str, term: str) -> bool:
    if not question or not term:
        return False
    if question == term:
        return True
    pattern = r"(?<!\w)" + re.escape(term) + r"(?!\w)"
    return re.search(pattern, question) is not None


def _term_present(
    question_norm: str,
    question_tokens: tuple[str, ...],
    term: str,
) -> bool:
    term_norm = normalize_term(term)
    if not term_norm:
        return False
    if _phrase_in(question_norm, term_norm):
        return True
    term_tokens = _tokens(term_norm)
    if len(term_tokens) <= 1:
        return False
    question_keys = {_token_key(token) for token in question_tokens}
    return all(_token_key(token) in question_keys for token in term_tokens)


def _matching_term(
    rule: AmbiguityRule,
    question_norm: str,
    question_tokens: tuple[str, ...],
) -> str | None:
    matches = [
        term
        for term in rule.terms
        if _term_present(question_norm, question_tokens, term)
    ]
    if not matches:
        return None
    return max(matches, key=lambda term: len(normalize_term(term)))


def _option_terms(
    option: AmbiguityOption,
    resolved: BusinessDefinition | None,
) -> list[str]:
    terms = [option.label, option.definition]
    if resolved is not None:
        terms.extend([resolved.name, *resolved.synonyms])
    return [term for term in terms if normalize_term(term)]


def _resolved_option(
    rule: AmbiguityRule,
    question_norm: str,
    question_tokens: tuple[str, ...],
    metadata: SemanticMetadata,
) -> tuple[ClarificationOption | None, tuple[str, ...]]:
    warnings: list[str] = []
    matches: list[ClarificationOption] = []
    for option in rule.options:
        resolved = metadata.business_definition(option.definition)
        if resolved is None:
            warnings.append(
                f"Ambiguity option {option.label!r} references unknown "
                f"business definition {option.definition!r}."
            )
        clarification_option = ClarificationOption(
            label=option.label,
            definition=option.definition,
            resolved_definition=resolved,
        )
        if any(
            _term_present(question_norm, question_tokens, term)
            for term in _option_terms(option, resolved)
        ):
            matches.append(clarification_option)
    if not matches:
        return None, tuple(warnings)
    if len(matches) > 1:
        warnings.append(
            "Multiple clarification options matched the question; using "
            f"{matches[0].label!r}."
        )
    return matches[0], tuple(warnings)


def detect_clarifications(
    question: str,
    metadata: SemanticMetadata | None = None,
) -> ClarificationResult:
    """Find ambiguity rules triggered by ``question``.

    A request is considered resolved when the question already contains one of
    the rule's documented option labels or business-definition synonyms. This
    lets a question such as *"best supplier by total inventory value"* proceed
    without asking again.
    """
    question = (question or "").strip()
    semantic = metadata or empty_metadata()
    if not question:
        return ClarificationResult(question=question, warnings=("question is empty",))

    question_norm = normalize_term(question)
    question_tokens = _tokens(question)
    requests: list[ClarificationRequest] = []
    warnings: list[str] = []

    for rule in semantic.ambiguities.values():
        matched_term = _matching_term(rule, question_norm, question_tokens)
        if matched_term is None:
            continue
        resolved, option_warnings = _resolved_option(
            rule,
            question_norm,
            question_tokens,
            semantic,
        )
        request = ClarificationRequest(
            rule=rule.name,
            matched_term=matched_term,
            question=rule.question,
            options=tuple(
                ClarificationOption(
                    label=option.label,
                    definition=option.definition,
                    resolved_definition=semantic.business_definition(
                        option.definition
                    ),
                )
                for option in rule.options
            ),
            requires_definition=rule.requires_definition,
            resolved_option=resolved,
            warnings=option_warnings,
        )
        requests.append(request)
        warnings.extend(option_warnings)

    return ClarificationResult(
        question=question,
        requests=tuple(requests),
        warnings=tuple(dict.fromkeys(warnings)),
    )


def _one_line(value: str, *, limit: int = 240) -> str:
    text = " ".join(str(value or "").split())
    if len(text) > limit:
        return text[: limit - 3].rstrip() + "..."
    return text


def build_clarification_context(
    request: ClarificationRequest,
    option: ClarificationOption,
) -> str:
    """Render the selected interpretation as compact prompt context."""
    lines = [
        "Clarification:",
        f"- Ambiguity: {_one_line(request.question)}",
        f"- Selected interpretation: {_one_line(option.label)} "
        f"({_one_line(option.definition)})",
    ]
    definition = option.resolved_definition
    if definition is None:
        lines.append(
            "- Warning: the selected interpretation is not linked to a "
            "documented business definition."
        )
        return "\n".join(lines)

    lines.append(f"- Definition: {_one_line(definition.definition)}")
    if definition.required_tables:
        lines.append(
            "- Required tables: "
            + ", ".join(_one_line(item, limit=40) for item in definition.required_tables)
        )
    if definition.required_columns:
        lines.append(
            "- Required columns: "
            + ", ".join(
                _one_line(item, limit=40) for item in definition.required_columns
            )
        )
    if definition.expression:
        lines.append(f"- Expression: {_one_line(definition.expression, limit=160)}")
    return "\n".join(lines)


def resolve_clarification(
    question: str,
    request: ClarificationRequest,
    selection: str,
) -> ClarificationResolution:
    """Resolve a request by option label or definition name.

    Raises:
        ValueError: If ``selection`` does not match an option in ``request``.
    """
    key = normalize_term(selection)
    if not key:
        raise ValueError("selection must not be empty")
    for option in request.options:
        if key in {
            normalize_term(option.label),
            normalize_term(option.definition),
        }:
            return ClarificationResolution(
                question=(question or "").strip(),
                request=request,
                option=option,
                context=build_clarification_context(request, option),
            )
    labels = ", ".join(repr(option.label) for option in request.options)
    raise ValueError(f"unknown clarification selection {selection!r}; expected {labels}")


def apply_clarification(
    question: str,
    request: ClarificationRequest,
    selection: str,
) -> ClarificationResolution:
    """Alias for :func:`resolve_clarification` used by the UI layer."""
    return resolve_clarification(question, request, selection)
