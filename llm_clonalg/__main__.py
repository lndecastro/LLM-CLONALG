"""Command-line interface, for running the experiments outside Colab (e.g., as a batch job).

Run (resumes automatically; finished runs in OUT/runs.jsonl are skipped):

    python -m llm_clonalg run --profile paper --provider nrp --out results/paper_nrp_gpt-oss

Build the LaTeX tables and PDF figures from the saved runs:

    python -m llm_clonalg report --profile paper --out results/paper_nrp_gpt-oss

The API key is read from the environment variable of the provider
(OPENAI_API_KEY or NRP_LLM_TOKEN); it is never printed or written to disk.
"""
from __future__ import annotations

import argparse
import os
import sys
import time


def _run(args) -> int:
    from .experiment import make_configs, run_all
    from .llm import NRP_MODELS, PROVIDERS, CachedClient, MockLLM, OpenAIClient

    cont, binp = make_configs(args.profile)
    prov = PROVIDERS[args.provider]
    model = args.model or prov["model"]
    os.makedirs(args.out, exist_ok=True)
    print(f"profile={args.profile} provider={args.provider} model={model} workers={args.workers}",
          flush=True)
    print(cont, flush=True)
    print(binp, flush=True)
    from .experiment import is_llm_algorithm
    needs_llm = any(is_llm_algorithm(a) for a in cont.algorithms) or binp is not None
    if args.profile == "smoke" or not needs_llm:
        inner = MockLLM(seed=0)  # never called when no algorithm needs an LLM
    else:
        if not os.environ.get(prov["key_env"]):
            print(f"{prov['key_env']} is not set", file=sys.stderr)
            return 2
        study = args.profile == "models"
        opts = {"reasoning_effort": prov.get("reasoning_effort")}
        if study:
            if args.provider == "nrp" and model not in NRP_MODELS:
                print(f"{model} has no entry in NRP_MODELS", file=sys.stderr)
                return 2
            known = NRP_MODELS.get(model, {})
            opts = {"reasoning_effort": known.get("reasoning_effort"),
                    "extra_body": known.get("extra_body"), "strict": True,
                    "call_log": os.path.join(args.out, "calls.jsonl")}
            print(f"{model}: expected checkpoint {known.get('checkpoint')}", flush=True)
        inner = OpenAIClient(model=model, temperature=args.temperature, max_tokens=args.max_tokens,
                             base_url=prov["base_url"], key_env=prov["key_env"],
                             timeout=prov.get("timeout", 120.0), **opts)
        if study:
            from .models_study import check_model
            print(check_model(inner), flush=True)
        t0 = time.time()
        inner.complete([{"role": "user", "content": 'Reply with the JSON {"ok": true}'}])
        print(f"test call ok ({time.time() - t0:.1f} s)", flush=True)
    llm = CachedClient(inner, os.path.join(args.out, "llm_cache.jsonl"))
    runs = run_all(args.out, cont, binp, llm, workers=args.workers, progress=False,
                   heartbeat_s=args.heartbeat)
    expected = (len(cont.algorithms) * len(cont.dims) * len(cont.function_ids) * cont.runs
                + (len(binp.algorithms) * binp.runs if binp is not None else 0))
    done = sum(1 for r in runs if r.get("algorithm") not in ("BestFit", "FirstFit", "WorstFit"))
    print(f"finished: {done} of {expected} runs in {os.path.join(args.out, 'runs.jsonl')}", flush=True)
    print("billed usage:", inner.usage.as_dict(), flush=True)
    # exit 1 if some runs failed, so a Kubernetes Job retries them (resume skips the rest)
    return 0 if done >= expected else 1


def _report(args) -> int:
    from . import plotting, stats
    from .experiment import load_runs, make_configs

    cont, binp = make_configs(args.profile)
    runs = load_runs(os.path.join(args.out, "runs.jsonl"))
    for extra in args.extra or []:  # e.g., the no-LLM controls run in a separate folder
        runs += load_runs(os.path.join(extra, "runs.jsonl"))
    controls = sorted({r["algorithm"] for r in runs if r.get("task") == "continuous"}
                      - set(cont.algorithms) - {a for a in {r["algorithm"] for r in runs} if "@" in a})
    tdir = os.path.join(args.out, "paper", "tables")
    fdir = os.path.join(args.out, "paper", "figures")
    os.makedirs(tdir, exist_ok=True)
    os.makedirs(fdir, exist_ok=True)
    stats.write_all_tables(runs, tdir, cont, binp, controls=controls)
    for d in cont.dims:
        plotting.convergence(runs, list(cont.function_ids), d,
                             os.path.join(fdir, f"convergence_d{d}.pdf"), names=stats.FUNCTION_NAMES)
    plotting.budget_law(runs, os.path.join(fdir, "budget_law.pdf"))
    plotting.binpacking_box(runs, os.path.join(fdir, "binpacking_box.pdf"),
                            ["LLM-CLONALG-code", "LMEA-code", "CLONALG-param", "GA-param"])
    best = min((r for r in runs if r.get("algorithm") == "LLM-CLONALG-code"),
               key=lambda r: r["test_f"], default=None)
    if best:
        with open(os.path.join(fdir, "best_heuristic.py"), "w") as fh:
            fh.write(best["best_x"])
    print(f"{len(runs)} runs; tables in {tdir}, figures in {fdir}")
    return 0


def _report_models(args) -> int:
    from .models_study import write_report
    print(write_report(args.root, args.controls, args.out))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m llm_clonalg")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run (or resume) the experiments")
    r.add_argument("--profile", default="paper", choices=["smoke", "pilot", "paper", "controls", "sensitivity",
                                                             "models", "models-controls"])
    r.add_argument("--provider", default="nrp", choices=["openai", "nrp"])
    r.add_argument("--model", default=None)
    r.add_argument("--out", required=True)
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--temperature", type=float, default=1.0)
    r.add_argument("--max-tokens", type=int, default=8192)
    r.add_argument("--heartbeat", type=float, default=300.0, help="seconds between status lines")
    r.set_defaults(func=_run)
    q = sub.add_parser("report", help="build tables and figures from saved runs")
    q.add_argument("--profile", default="paper", choices=["smoke", "pilot", "paper", "controls", "sensitivity",
                                                             "models", "models-controls"])
    q.add_argument("--out", required=True)
    q.add_argument("--extra", nargs="*", help="other result folders to include (e.g., controls)")
    q.set_defaults(func=_report)
    m = sub.add_parser("report-models", help="tables and figure of the multi-model study")
    m.add_argument("--root", required=True, help="folder with one result folder per model")
    m.add_argument("--controls", required=True, help="result folder of profile models-controls")
    m.add_argument("--out", required=True)
    m.set_defaults(func=_report_models)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
