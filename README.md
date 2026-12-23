# LLM-CLONALG

Clonal selection (CLONALG) with a large language model as the hypermutation operator.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lndecastro/llm-clonalg/blob/main/notebooks/LLM_CLONALG_experiments.ipynb)

LLM-CLONALG keeps selection, cloning, re-selection, and receptor editing from CLONALG
(de Castro and Von Zuben, IEEE TEVC 2002) and asks an LLM to write the clones. The
inverse-affinity law of CLONALG, alpha = exp(-rho * f_norm), becomes an **edit budget**
written in the prompt: at most `k = ceil(alpha * D)` variables may change, each by at most
`alpha * r_max * (upper - lower)`. Proposals are projected onto the budget, so the law holds
exactly, and the fraction of proposals that already respected it (the *budget compliance*)
is logged. For program antibodies the budget is a maximum number of changed lines.

## Contents

| Path | What it is |
|---|---|
| `llm_clonalg/` | Python package: CLONALG engine, Gaussian and LLM hypermutation, GA and LMEA baselines, BBOB-style functions, online bin packing task, statistics, figures, cost estimate |
| `notebooks/LLM_CLONALG_experiments.ipynb` | Colab notebook that runs every experiment and writes every table and figure of the paper |
| `paper/` | IEEE TEVC manuscript (`main.tex`), verified `references.bib`, tables and figures written by the notebook |
| `tests/` | Offline tests (no API key needed) |

## Quick start

```bash
pip install -e ".[dev]"
pytest -q                      # offline, uses a mock LLM
```

```python
import numpy as np
from llm_clonalg import make_problem, clonalg, CLONALGConfig, LLMHypermutation, OpenAIClient

p = make_problem(fid=15, dim=10)                  # rotated Rastrigin
llm = OpenAIClient(model="gpt-4o-mini")           # reads OPENAI_API_KEY from the environment
op = LLMHypermutation(llm, rho=3.0, r_max=0.5)
rand = lambda n, rng, ctx: [rng.uniform(p.lower, p.upper) for _ in range(n)]
res = clonalg(p, rand, op, CLONALGConfig(max_evals=1000), np.random.default_rng(0),
              {"lower": p.lower, "upper": p.upper})
print(res["best_f"], res["stats"])
```

## Running the experiments (Colab)

1. Open the notebook with the badge above.
2. Choose the LLM provider in cell 3:
   * `PROVIDER = "openai"`: OpenAI API (paid). Add a Colab secret named `OPENAI_API_KEY`.
   * `PROVIDER = "nrp"`: the free LLM service of the [National Research Platform](https://nrp.ai) for researchers at InCommon institutions (open-weight models such as `gpt-oss` and `qwen3`, OpenAI-compatible endpoint). Ask NRP for an LLM-enabled namespace, create a token at <https://nrp.ai/llmtoken>, and add it as a Colab secret named `NRP_LLM_TOKEN`.

   Keys are never printed, written to disk, or committed.
3. Choose a profile: `smoke` (offline mock, free, results meaningless), `pilot` (about 1.2 USD), or `paper` (about 51 USD).
4. Read the cost estimate, set `CONFIRM_SPEND = True`, and run. Runs and LLM responses are stored on Google Drive, so an interrupted session resumes where it stopped.
5. The notebook writes `paper/tables/*.tex` and `paper/figures/*.pdf` and offers a zip download.

### Cost estimate (gpt-4o-mini, prices of 17 Dec 2026)

| Profile | LLM queries | Input tokens | Output tokens | Estimated cost |
|---|---|---|---|---|
| pilot | 2,065 | 1.4 M | 1.6 M | about 1.2 USD |
| paper | 66,840 | 49 M | 73 M | about 51 USD |

Estimates include a 30% margin. Prices are in `llm_clonalg/cost.py`; check
<https://developers.openai.com/api/docs/pricing> before a large run. With 16 parallel
workers the paper profile needs a few hours; a low OpenAI rate-limit tier may require
fewer workers (the client retries on HTTP 429).

## Experimental design (paper profile)

* Continuous: BBOB f1, f2, f3, f8, f10, f15, f17, f19 (f* = 0, instance 1), D = 5 and 10,
  1000 evaluations, 30 runs. Algorithms: LLM-CLONALG, LLM-CLONALG-fixed (ablation, same
  budget for all antibodies), CLONALG, real-coded GA, LMEA. LLM-CLONALG and LMEA use the
  same number of queries (45 per run).
* Online bin packing (Weibull, capacity 100): heuristics evolved on 5 x 500 items and tested
  on 5 x 5000 items, 200 evaluations, 30 runs. LLM-CLONALG and LMEA evolve programs; CLONALG
  and GA evolve the weights of a linear priority; best fit and first fit are references.
* Statistics: Wilcoxon rank-sum with Holm correction per problem; Friedman test with Holm
  post-hoc against LLM-CLONALG.

## License

MIT

## Long runs as a batch job on NRP

Colab sessions end after about 12 hours. For the multi-day `paper` profile, the experiments can
run as a Kubernetes Job in an NRP namespace, with the command-line interface
`python -m llm_clonalg run|report`. See [k8s/README.md](k8s/README.md).

