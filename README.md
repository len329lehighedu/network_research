# Network research

This repository studies epidemic spread under attendance schedules and the incentives to follow attendance recommendations.

| Path | Contents |
|---|---|
| [`STATE.md`](STATE.md) | Current round: latest requests, step checklist, running jobs, open items |
| [`DECISIONS.md`](DECISIONS.md) | Append-only log of model, parameter and baseline decisions |
| [`CODE_MAP.md`](CODE_MAP.md) | Map of the core scripts, random-stream conventions and known pitfalls |
| [`reports/`](reports/README.md) | One report per email round, with complete tables and reproduction commands |
| [`network_sis/`](network_sis/README.md) | SIS simulation code and saved community data |
| [`game/`](game/README.md) | Attendance game code and saved results |
| [`reinforcement_learning/`](reinforcement_learning/) | Recommenders, RL, community rules, runners and summarizers, with saved data |
| [`figures_code/`](figures_code/) → [`figures/`](figures/) | Paper figures (`outline/`) and each round's figures (`roundNN/`); rules and index in [`figures/README.md`](figures/README.md) |
| [`graphs/`](graphs/) | Early SIS figures |
| [`pdfs/`](pdfs/) | Model derivations and research notes |
| [`emails/`](emails/) | Email drafts, one per round |
| [`tools/`](tools/) | Utilities (plain text of the email log) |
| [`archive/`](archive/) | Older per-round handoff notes, replaced by `STATE.md` |

## Setup

From the repository root, use Python 3.14 and install the pinned dependencies:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```
