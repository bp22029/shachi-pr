# NOTICE

This repository is derived from **Shachi** (Sakana AI), licensed under the Apache License, Version 2.0.
The full licence text is in [`LICENSE`](LICENSE).

Apache-2.0 section 4(b) requires modified files to carry prominent notices stating that they were
changed. The modified files identify that fact directly; this file summarizes the modification
boundary. **When you change a file that came from upstream, mark it there and add it here.** Files
added by this copy are not modifications of the original work, but are listed for orientation.

Upstream: https://github.com/SakanaAI/shachi — arXiv:2509.21862

## Modified upstream files

### `.gitignore`

Added entries for files that exist only in this copy: a local directory for reference PDFs
(`/paper/`), the synthetic-population data under `data/`, local diagnostic scripts, local
research-management and machine-specific documentation, and unpublished analysis outputs and result
narratives. Analysis scripts remain tracked. No upstream entry was removed.

### `README.md`

Added an English overview of this derivative, its information-board research extension, the
experimental conditions, the public/private repository boundary, and a verified quick-start section.
The original Shachi README is preserved below it.

## Files added by this copy

Not modifications of the original work; listed so the boundary is visible.

| Path | What it is |
| --- | --- |
| `NOTICE.md` | Attribution and modification notices for this derivative |
| `README.ja.md` | Japanese overview of this derivative and its public/private boundary |
| `.env.example` | Placeholder-only connection configuration for an OpenAI-compatible server |
| `src/shachi/env/infoboard/` | Information-board environment (products × attributes, one cell per tool call) |
| `src/shachi/agent/infoboard.py` | Multi-turn function-calling agent |
| `scripts/main_toolprobe.py`, `scripts/analyze_toolprobe.py` | Entrypoint and analysis for the tool-calling probe |
| `configs/config_toolprobe.yaml`, `configs/task/infoboard_probe.yaml`, `configs/agent/infoboard_probe.yaml` | Their Hydra configs |
| `tests/test_infoboard_probe.py` | Tests for the above |
| `scripts/main_adoption.py`, `scripts/analyze_adoption.py`, `scripts/build_population.py` | Adoption runner, trace analysis, and local population-data preparation |
| `configs/config_adoption.yaml`, `configs/task/adoption.yaml`, `configs/agent/adoption.yaml` | Sequential-adoption experiment configuration |
| `scripts/export_plan5_metrics.py`, `scripts/choice_distribution.py` | Write metrics out as CSV — one row per condition/seed/round and per agent-round — and calculate the choice distribution by utility rank |
| `tests/test_adoption_*.py`, `tests/test_budget_enforcement.py`, `tests/test_thinking_log.py` | Tests for the adoption environment, metrics, failure recovery, budget enforcement, and trace recording |
| `analysis/*.py` | Post-hoc analysis and plotting scripts; unpublished outputs and result narratives are not distributed |

## Attribution

| Component | Source | Licence |
| --- | --- | --- |
| Simulation framework | **Shachi** — Sakana AI / [arXiv:2509.21862](https://arxiv.org/abs/2509.21862) | Apache License 2.0 |
| Auction environment | **AuctionArena** / [arXiv:2310.05746](https://arxiv.org/abs/2310.05746) | per the original |

The other environments under `src/shachi/env/` are ports of their respective papers' implementations,
carried over from upstream unchanged. See upstream for their provenance.
