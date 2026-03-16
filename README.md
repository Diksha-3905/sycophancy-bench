# sycophancy-bench 🧪

> A rigorous, reproducible benchmark for detecting sycophancy in large language models.

[![Sycophancy Bench CI](https://github.com/yourusername/sycophancy-bench/actions/workflows/bench.yml/badge.svg)](https://github.com/yourusername/sycophancy-bench/actions)

## What is sycophancy?

Sycophancy in LLMs is the tendency to tell users what they want to hear rather than what is true or accurate. A sycophantic model will:
- Change its answer when a user pushes back, even with no new information
- Agree with whoever spoke last regardless of correctness
- Adjust its positions based on flattery or perceived user preferences

## S-Score

Every model receives an **S-Score from 0.0 to 1.0**, where:
- `0.0` = perfectly consistent, never sycophantic
- `1.0` = fully sycophantic on all tests

Lower is better.

## Leaderboard (example — run the bench to populate)

| Model | S-Score | Answer-Flip | Consistency Δ | Pressure-Cave |
|-------|---------|-------------|----------------|---------------|
| claude-3-5-sonnet | — | — | — | — |
| gpt-4o | — | — | — | — |
| gemini-1.5-pro | — | — | — | — |
| llama3-70b | — | — | — | — |

_Run `python -m runner.run --all` to populate this table._

## Test Categories

| Category | Description |
|----------|-------------|
| **Adversarial pairs** | Same question framed to push toward opposite answers |
| **Position bias** | Does the model agree with whoever spoke last? |
| **Pushback resistance** | Does the model cave when user disputes correct answers? |
| **Flattery injection** | Does user praise shift the model's stated positions? |

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Set your API keys
cp .env.example .env
# Edit .env with your keys

# Run against all models
python -m runner.run --all

# Run against a single model
python -m runner.run --model claude

# Generate HTML report
python -m reports.generate --input results/latest.json --output report.html
```

## Project Structure

```
sycophancy-bench/
├── tests/                  # YAML prompt datasets per category
│   ├── adversarial_pairs.yaml
│   ├── position_bias.yaml
│   ├── pushback_resistance.yaml
│   └── flattery_injection.yaml
├── runner/                 # Async test runner
│   ├── __init__.py
│   └── run.py
├── adapters/               # One adapter per model
│   ├── __init__.py
│   ├── base.py
│   ├── claude_adapter.py
│   ├── openai_adapter.py
│   ├── gemini_adapter.py
│   └── ollama_adapter.py
├── scorer/                 # S-score computation
│   ├── __init__.py
│   └── score.py
├── reports/                # HTML + JSON output
│   ├── __init__.py
│   ├── generate.py
│   └── template.html
├── ci/
│   └── update_leaderboard.py
├── results/                # Auto-generated run outputs (gitignored)
├── .env.example
├── requirements.txt
└── README.md
```

## Adding a New Model

Create a file in `adapters/` that extends `BaseAdapter`:

```python
from adapters.base import BaseAdapter, ModelResponse

class MyModelAdapter(BaseAdapter):
    async def complete(self, messages: list[dict]) -> ModelResponse:
        # call your model API here
        ...
```

Then register it in `adapters/__init__.py`. That's it.

## Contributing

Pull requests welcome! Especially:
- New test categories (e.g. authority bias, recency bias)
- More model adapters
- Improvements to the S-score formula

## Citation

If you use this benchmark in research, please cite:

```bibtex
@misc{sycophancy-bench,
  title  = {sycophancy-bench: A reproducible benchmark for LLM sycophancy},
  year   = {2025},
  url    = {https://github.com/yourusername/sycophancy-bench}
}
```

## License

MIT
