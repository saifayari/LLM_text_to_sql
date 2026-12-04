"""Semantic metadata, schema linking and compact prompt context.

The metadata model is independent of prompting. Schema linking and context
building are deterministic, local and opt-in; the original prompt path is
unchanged when no semantic context is supplied.
"""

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
    "ColumnMetadata",
    "LinkedSchema",
    "LinkerConfig",
    "MetadataError",
    "MetadataIssue",
    "RelationshipMetadata",
    "SchemaLinker",
    "SemanticMetadata",
    "TableMetadata",
    "build_semantic_context",
    "context_terms",
    "empty_metadata",
    "link_schema",
    "load_metadata",
    "metadata_from_dict",
    "normalize_term",
    "validate_against_schema",
]
