"""Semantic metadata, schema linking, clarification and compact prompt context.

The metadata model is independent of prompting. Schema linking, clarification
and context building are deterministic, local and opt-in; the original prompt
path is unchanged when no semantic context is supplied.
"""

from app_core.semantic.checks import SemanticCheckResult, check_semantic_sql
from app_core.semantic.clarification import (
    ClarificationOption,
    ClarificationRequest,
    ClarificationResolution,
    ClarificationResult,
    apply_clarification,
    build_clarification_context,
    detect_clarifications,
    resolve_clarification,
)
from app_core.semantic.context import build_semantic_context, context_terms
from app_core.semantic.linking import (
    LinkedSchema,
    LinkerConfig,
    SchemaLinker,
    link_schema,
)
from app_core.semantic.metadata import (
    AmbiguityOption,
    AmbiguityRule,
    BusinessDefinition,
    ColumnMetadata,
    MetadataError,
    MetadataIssue,
    RelationshipMetadata,
    SemanticMetadata,
    TableMetadata,
    empty_metadata,
    load_metadata,
    metadata_from_dict,
    normalize_term,
    validate_against_schema,
)

__all__ = [
    "AmbiguityOption",
    "AmbiguityRule",
    "BusinessDefinition",
    "ClarificationOption",
    "ClarificationRequest",
    "ClarificationResolution",
    "ClarificationResult",
    "ColumnMetadata",
    "LinkedSchema",
    "LinkerConfig",
    "MetadataError",
    "MetadataIssue",
    "RelationshipMetadata",
    "SchemaLinker",
    "SemanticCheckResult",
    "SemanticMetadata",
    "TableMetadata",
    "apply_clarification",
    "build_clarification_context",
    "build_semantic_context",
    "check_semantic_sql",
    "context_terms",
    "detect_clarifications",
    "empty_metadata",
    "link_schema",
    "resolve_clarification",
    "load_metadata",
    "metadata_from_dict",
    "normalize_term",
    "validate_against_schema",
]
