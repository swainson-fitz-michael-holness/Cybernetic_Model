# Cybernetic Model

An adaptive odd-only inverse Collatz explorer with cybernetic control.

The runtime combines:
- Information-weighted residue coverage over lenses `M = 2^p * 3^q`
- Signature entropy tracking and entropy-drop scoring
- Model-predictive planning over inverse actions
- Homeostatic gain adaptation (exploration/cost/entropy balancing)
- Online learning (`UCB` action bandit + linear value estimator)

## Setup

1. Create and activate the virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies (none required beyond stdlib):

```bash
pip install -r requirements.txt
```

## Quick Start

Run adaptive exploration:

```bash
python3 cyber_collatz_explorer.py \
  --steps 20000 \
  --max-a 40 \
  --p-max 6 \
  --q-max 4 \
  --report-every 500 \
  --out-jsonl runs/cyber_collatz.jsonl
```

Build an inverse certificate path for a specific odd target:

```bash
python3 cyber_collatz_explorer.py --target 117
```

## Advanced Control Knobs

Planning:
- `--planning-horizon` (default `2`)
- `--planning-width` (default `3`)
- `--planning-candidates` (default `48`)
- `--planning-weight` (default `0.45`)
- `--gamma` (default `0.92`)

Learning:
- `--bandit-c` (UCB exploration)
- `--value-lr`, `--value-l2`

Homeostasis:
- `--adaptation-rate`
- `--target-frontier`
- `--target-entropy-rate`

Search policy:
- `--accept-top-k`
- `--accept-score-min`
- `--diversity-penalty`
- `--max-bitlen`, `--max-depth`

## Notes

- This system is an adaptive structural explorer, not a Collatz proof engine.
- `runs/cyber_collatz.jsonl` records accepted nodes and controller telemetry.
