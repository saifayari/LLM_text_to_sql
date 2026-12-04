# Semantic evaluation v1

- Cases: 14
- Passed: 14
- Overall pass rate: 1.000
- Model called: `false`
- SQL executed: `false`
- Execution accuracy measured: `false`
- Semantic warnings blocking: `false`

| Component | n | Passed | Pass rate |
|---|---:|---:|---:|
| clarification | 3 | 3 | 1.000 |
| schema_linking | 5 | 5 | 1.000 |
| semantic_checks | 6 | 6 | 1.000 |

This is a deterministic regression test for schema linking, clarification and advisory semantic checks.
It is **not** SQL-generation accuracy, execution accuracy, or evidence that a model will not make semantic errors.
Structural validation and read-only execution safeguards remain unchanged.
