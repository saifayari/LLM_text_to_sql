# Semantic metadata

`metadata/` contains optional, human-authored business context for a database.
The metadata layer is **not required** for the existing Text2SQL workflow: when
no metadata is supplied, the application continues to use the pasted DDL
exactly as before.

Phase 1 provides the format, the JSON loader and schema validation. Phase 2
adds deterministic schema linking and compact prompt context. Clarification and
Streamlit integration are added in later phases.

## Format

Use one JSON file per database. The top-level object supports:

| Key | Required | Meaning |
|---|---|---|
| `version` | no | Format version, currently `1`. |
| `database` | no | Human-readable database name. |
| `dialect` | no | SQL dialect, default `sqlite`. |
| `tables` | no | Table descriptions, keyed by table name. |
| `relationships` | no | Foreign-key or documented join relationships. |
| `business_definitions` | no | Business metrics and domain terminology. |
| `ambiguities` | no | Terms that may need a clarification question. |

Table and column names are matched case-insensitively. Unknown JSON keys are
ignored so future versions can add fields without breaking older deployments.

### Tables and columns

```json
{
  "tables": {
    "inv_detail": {
      "description": "One inventory line item per product and receipt.",
      "purpose": "Track product quantities, prices and suppliers.",
      "synonyms": ["inventory", "stock", "items", "products"],
      "columns": {
        "item_name": {
          "type": "TEXT",
          "description": "Name of the inventory item or product.",
          "business_meaning": "Product name used to identify what is in stock.",
          "synonyms": ["item", "product", "product name"],
          "sample_values": ["Laptop", "Phone", "PC"],
          "value_aliases": {
            "PC": ["personal computer", "desktop"]
          }
        }
      }
    }
  }
}
```

`sample_values` are **curated in the file**. The metadata loader never connects
to a live database and never samples production data. This avoids leaking
credentials or sensitive values into the prompt.

### Relationships

```json
{
  "relationships": [
    {
      "from_table": "inv_detail",
      "from_column": "supplier_id",
      "to_table": "suppliers",
      "to_column": "id",
      "description": "Each inventory row can reference one supplier.",
      "join_condition": "inv_detail.supplier_id = suppliers.id"
    }
  ]
}
```

The DDL foreign keys remain authoritative for safety. Relationship metadata
adds descriptions and can document joins that are not expressed as SQLite
foreign keys.

### Business definitions

```json
{
  "business_definitions": {
    "inventory_value": {
      "definition": "Total value of inventory, calculated as quantity multiplied by unit_price.",
      "synonyms": ["inventory value", "stock value"],
      "required_tables": ["inv_detail"],
      "required_columns": ["quantity", "unit_price"],
      "expression": "quantity * unit_price"
    }
  }
}
```

`expression` is documentation/context. It is **not executed** as arbitrary SQL.
Semantic checks use the required tables/columns to emit advisory warnings when a
generated query appears to ignore a matched definition, but they are not a
replacement for SQL validation.

### Ambiguity rules

```json
{
  "ambiguities": {
    "best_selling": {
      "terms": ["best-selling", "best selling", "top product"],
      "question": "How should best-selling products be measured?",
      "options": [
        {"label": "Most units sold", "definition": "units_sold"},
        {"label": "Highest revenue", "definition": "revenue"},
        {"label": "Most orders", "definition": "order_count"}
      ],
      "requires_definition": true
    }
  }
}
```

The example above only makes sense when the schema actually contains sales or
order data. The demo metadata uses a schema-appropriate `top_supplier` rule
instead. An ambiguity rule is not a business definition: it records that a
question needs clarification until a documented definition resolves it.

## Clarification

The clarification layer is deterministic and model-free:

```python
from app_core.semantic import detect_clarifications, resolve_clarification

result = detect_clarifications(question, metadata)
if result.needs_clarification:
    request = result.first_unresolved
    resolution = resolve_clarification(question, request, selection)
    context += "\n\n" + resolution.context
```

A request is already resolved when the question contains one of the option
labels or a synonym of the option's business definition. Unresolved questions
are never silently assigned a default meaning. If an option points to a missing
business definition, detection reports a warning and the option remains
selectable but carries no invented definition.

## Service and UI integration

`app_core.service.ask(..., metadata=metadata)` runs clarification detection,
schema linking, context building, generation, full-schema validation/execution
and advisory semantic checks. Pass `clarification_selection` (and optionally
`clarification_rule`) after the user chooses an interpretation. The result
exposes `linked_schema`, `semantic_context`, `semantic_warnings`, `clarification`
and `clarification_resolution`.

The Streamlit app loads `metadata/demo_inventory.json` by default (override with
`SEMANTIC_METADATA_PATH`). It enables metadata only when
`validate_against_schema()` reports no issues, shows a clarification card, and
provides a semantic trace plus a metadata explorer. If metadata is stale or the
schema was edited, the app falls back to the baseline prompt and displays the
mismatch.

## Validation

```python
from app_core.semantic import load_metadata, validate_against_schema

metadata = load_metadata("metadata/demo_inventory.json")
issues = validate_against_schema(metadata, schema_ddl)
```

`load_metadata` raises `MetadataError` for malformed JSON or invalid structure.
`validate_against_schema` returns warnings for stale tables, columns,
relationships or business-definition requirements; it never crashes the app.

## Schema linking

The linker uses table/column names, synonyms, sample values, value aliases,
business definitions and DDL foreign keys to choose a prompt table subset:

```python
from app_core.semantic import build_semantic_context, link_schema

linked = link_schema(question, schema_ddl, metadata)
context = build_semantic_context(linked, metadata)
```

Defaults are `max_tables=6`, `min_table_score=3.0`, `relative_score=0.75`,
`fuzzy_threshold=0.86`, a 2,400-character context cap, eight described columns
per table and four sample values per column. If there is no strong match, the
schema cannot be parsed, or explicit/required tables exceed the limit, the
linker returns the full schema with `fallback=True` and a warning. The linked
DDL is only for prompting; full-schema validation and read-only execution
remain authoritative.

## Demo file

`demo_inventory.json` describes the two-table demo schema used by the
Streamlit app:

- `inv_detail`: inventory rows, including `item_name`, `quantity`,
  `unit_price`, `supplier_id` and `received_on`;
- `suppliers`: supplier names and cities.

The demo maps the value `PC` to `inv_detail.item_name` through
`sample_values`/`value_aliases`. It does not assume a `cat_id2` column; a
different database can add one by editing its own metadata file.

## Extending to another database

1. Copy `demo_inventory.json` to a new file.
2. Replace the table, column, relationship and definition entries with the new
   schema's business context.
3. Run `validate_against_schema` against the new DDL.
4. Keep sample values small and non-sensitive.
5. Do not add a business definition unless it is actually agreed for that
   database; the assistant must not invent one.
