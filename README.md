# inference-feasibility

Memory-budgeting, feasibility and capacity-planning tools from Nivluma
Research's study of running DeepSeek-V4.1-1214 (a ~600 GB MoE) on two
16 GiB-memory Mac minis — including a bounded GGUF metadata inspector.

## Components

| Path | Component |
| --- | --- |
| `grok/feasibility.py` | Necessary-condition feasibility calculator (791 lines): memory floors, KV budgets, expert-residency requirements. |
| `grok/physics.py` | Calibrated physical model constants and helpers. |
| `grok/traces.py`, `grok/evaluate.py` | Trace-driven feasibility evaluation over archived runs. |
| `limits/analyze.py` | Milestone/residency analysis over phase-2 campaign logs. |
| `phase3/study.py` | Cold-MoE study: receipt-verified run records, per-scenario gap modelling. |
| `phase3/inventory.py` | Bounded GGUF directory metadata reader — parses only the metadata shard; an original, dependency-free GGUF parser. |
| `phase3/REPORT.md` | Phase-3 feasibility report (sanitized). |
| `scripts/{compute_demand,storage_floor}.py` | Tensor-demand and NVMe storage-floor calculators. |
| `tracecore/` | Vendored shared trace parsers used by the studies. |
| `data/` | Sanitized trace fixtures, run records (`phase2/results/runs.csv`), model metadata. |

## Requirements

- Python ≥ 3.10. **Standard library only.**
- `INFERENCE_FEASIBILITY_DATA` — fixture root (default `./data`).

## Running the tests

```bash
python3 grok/test_feasibility.py   # 23 checks
python3 grok/test_phase2.py        # trace-driven replay checks
python3 limits/test_limits.py      # milestone analysis checks
```

## Limitations

- Feasibility outputs are **necessary-condition bounds**, not performance
  guarantees; they were calibrated on Apple-silicon unified-memory nodes.
- `phase3/inventory.py` reads GGUF metadata only — it does not load tensors.
- `data/phase2/results/runs.csv` records 93 historical runs. Ten rows pin
  sanitized log files shipped in `data/`; the other 83 retain the original
  research-archive hashes. Those 83 logs are not included and cannot be
  replayed from this release. `data/phase2/results/fixture-coverage.csv`
  lists every run, digest, availability, and (only if shipped) relative path.
  The measurements in `runs.csv` are unchanged.

## License

Apache-2.0. Copyright 2026 Nivluma Research. See `LICENSE`.
