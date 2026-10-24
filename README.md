# ElkapodCPG

Central Pattern Generator (CPG) for the Elkapod robot written in Python.

## Installation

Install into an existing environment

```bash
pip install -e /path/to/ElkapodCPG          # library only
pip install -e "/path/to/ElkapodCPG[dev]"   # + pytest, ruff, mypy
```

Requires Python >= 3.12. The only runtime dependency is `numpy`.

## Package layout

| Module         | Intended contents      |
| -------------- | ---------------------- |
| `oscillators/` | `Oscillator` interface |
| `config.py`    | `CPGConfig`            |

