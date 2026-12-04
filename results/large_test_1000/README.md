# Larger held-out check (1,000 examples)

This is a **larger held-out check**, not a new benchmark. It uses the same
`b-mc2/sql-create-context` distribution as the main 300-example test, but takes
1,000 examples from source indices that were not used by train, validation, or
the original test split.

- Split generator: `data/make_large_test.py`
- Seed: `42`
- Overlap with train/validation/test: none
- Test file: `data/processed/test_large_1000.jsonl` (gitignored, reproducible)
- Model: `out/gguf/qwen2.5-coder-1.5b-sql-q4_k_m.gguf`
- Decoding: greedy, CPU, 12 threads, no agent/retries

Reproduce:

```powershell
.\.venv-app\Scripts\python.exe eval\evaluate.py `
  --configs fine_tuned_zero_shot `
  --model-kind gguf `
  --gguf-model out\gguf\qwen2.5-coder-1.5b-sql-q4_k_m.gguf `
  --test-file data\processed\test_large_1000.jsonl `
  --results-dir results\large_test_1000 `
  --max-examples 1000 `
  --n-threads 12
```

## Results

| Metric | Value |
|---|---:|
| Examples | 1,000 |
| Gold executable | 991 / 1,000 |
| Execution accuracy | **83.0%** |
| Execution accuracy on gold-executable subset | **83.8%** |
| Exact match | **71.0%** |
| Valid SQL | **97.6%** |
| Hallucinated identifiers | **1.7%** |
| Mean latency | 2.85 s |
| Error rate | 0.9% |

The 300-example Q4_K_M result is 83.7% execution accuracy / 75.7% exact match /
97.7% valid SQL. The larger run is consistent on execution accuracy; exact
match is about 4.7 points lower on the larger split.

## Failure notes

Of the 170 execution failures:

- **119** produced valid SQL but the wrong result (semantic/schema-linking
  errors: wrong aggregation, join, filter, or table).
- **21** produced invalid SQL.
- **9** had a gold query that could not execute (dataset defects such as
  missing columns or unparseable DDL).
- **21** had identical gold and predicted SQL but still failed the result
  comparison; this is consistent with order-sensitive/no-`ORDER BY` evaluation
  noise rather than a model error.

A further **141** predictions were execution-correct but not string-identical
to the gold SQL (semantically equivalent queries).

## Caveats

- Execution accuracy uses the deterministic synthetic SQLite sandbox, not a
  real production database.
- Exact match is strict SQL-string equality; 141 execution-correct predictions
  are counted as exact-match misses.
- The fine-tuned model is a 200-step QLoRA run, not the full 2-epoch schedule.
- This is an in-distribution held-out check, not Spider/BIRD or an external
  benchmark.
