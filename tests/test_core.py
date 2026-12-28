import numpy as np
import pytest

from llm_clonalg import binpacking as bp
from llm_clonalg.benchmarks import FUNCTION_IDS, _make, make_problem
from llm_clonalg.clonalg import CLONALGConfig, clonalg
from llm_clonalg.cost import estimate
from llm_clonalg.experiment import make_configs, run_all
from llm_clonalg.llm import CachedClient, MockLLM, extract_json
from llm_clonalg.operators import (GaussianHypermutation, LLMHypermutation, mutation_intensity,
                                   normalized_affinity, project_to_budget)
from llm_clonalg.stats import holm, write_all_tables


@pytest.mark.parametrize("fid", FUNCTION_IDS)
@pytest.mark.parametrize("dim", [2, 5, 10])
def test_optimum_is_zero(fid, dim):
    p = make_problem(fid, dim)
    rng = np.random.default_rng(10_000 * fid + 1)
    xopt = rng.uniform(-4, 4, dim)
    if fid == 8:
        from llm_clonalg.benchmarks import random_rotation
        random_rotation(dim, rng); random_rotation(dim, rng)
        xopt = rng.uniform(-3, 3, dim)
    if fid == 19:
        from llm_clonalg.benchmarks import random_rotation
        R = random_rotation(dim, rng)
        xopt = R.T @ (np.full(dim, 0.5) / max(1.0, np.sqrt(dim) / 8.0))
    assert abs(p(xopt)) < 1e-8
    x = np.random.default_rng(1).uniform(-5, 5, dim)
    assert p(x) > 0


def test_affinity_and_intensity():
    fn = normalized_affinity([3.0, 1.0, 2.0])
    assert np.allclose(fn, [0.0, 1.0, 0.5])
    a = mutation_intensity(fn, 3.0)
    assert a[1] < a[2] < a[0] and np.isclose(a[0], 1.0)


def test_projection_enforces_budget():
    lo, hi = -5 * np.ones(4), 5 * np.ones(4)
    parent = np.zeros(4)
    clone = np.array([1.0, -2.0, 0.05, 0.0])
    radius = np.full(4, 0.5)
    out, ok = project_to_budget(parent, clone, radius, 1, lo, hi)
    assert not ok
    assert np.count_nonzero(out) == 1 and np.max(np.abs(out)) <= 0.5 + 1e-12
    out2, ok2 = project_to_budget(parent, np.array([0.1, 0, 0, 0]), radius, 1, lo, hi)
    assert ok2 and np.allclose(out2, [0.1, 0, 0, 0])


def test_llm_operator_respects_inverse_affinity():
    llm = MockLLM(0, violation_rate=0.5, failure_rate=0.0)
    op = LLMHypermutation(llm, rho=3.0, r_max=0.2)
    lo, hi = -5 * np.ones(5), 5 * np.ones(5)
    rng = np.random.default_rng(0)
    parents = [rng.uniform(lo, hi) for _ in range(5)]
    fp = [1.0, 2.0, 3.0, 4.0, 5.0]
    fn = normalized_affinity(fp)
    ctx = {"lower": lo, "upper": hi, "memory": [(parents[0], 1.0)]}
    clones = op(parents, fp, fn, 4, ctx, rng)
    alpha = mutation_intensity(fn, 3.0)
    for x, cl, a in zip(parents, clones, alpha):
        assert len(cl) == 4
        for c in cl:
            assert np.max(np.abs(c - x)) <= a * 0.2 * 10 + 1e-9  # r_max=0.2 below
    assert op.stats.queries == 1 and op.stats.proposals > 0
    assert 0 <= op.stats.as_dict()["compliance_rate"] <= 1


def test_llm_operator_falls_back_on_garbage():
    class Garbage(MockLLM):
        def complete(self, messages, meta=None, temperature=None):
            return "not json"
    op = LLMHypermutation(Garbage())
    lo, hi = -5 * np.ones(3), 5 * np.ones(3)
    rng = np.random.default_rng(0)
    out = op([np.zeros(3)], [1.0], np.array([1.0]), 3, {"lower": lo, "upper": hi}, rng)
    assert len(out[0]) == 3 and op.stats.failed_queries == 1 and op.stats.fallback_clones == 3


def test_classical_clonalg_improves_sphere():
    p = make_problem(1, 5)
    rng = np.random.default_rng(0)
    cfg = CLONALGConfig(max_evals=2000)
    res = clonalg(p, lambda n, r, c: [r.uniform(p.lower, p.upper) for _ in range(n)],
                  GaussianHypermutation(), cfg, rng, {"lower": p.lower, "upper": p.upper})
    assert res["evals"] == 2000 and res["best_f"] < 1.0


def test_extract_json_variants():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Here: {"a": [1, 2]} done') == {"a": [1, 2]}
    with pytest.raises(ValueError):
        extract_json("nothing")


def test_sandbox_and_binpacking():
    inst = bp.weibull_instances(2, 200, seed=0)
    bf = bp.excess_percent(bp.compile_priority(bp.BEST_FIT), inst)
    assert bf == pytest.approx(bp.excess_percent(bp.param_priority(np.eye(6)[0]), inst))
    with pytest.raises(Exception):
        bp.compile_priority("import os\ndef priority(item, bins):\n    return bins\n")
    with pytest.raises(Exception):
        bp.compile_priority("def priority(item, bins):\n    return ().__class__\n")
    ev = bp.CodeEvaluator(inst, timeout=5, workers=1)
    assert ev(bp.BEST_FIT) == pytest.approx(bf)
    assert ev("def priority(item, bins):\n    while True:\n        pass\n") == float("inf")
    assert ev("syntax error(") == float("inf")
    ev.close()
    assert bp.changed_lines(bp.BEST_FIT, bp.BEST_FIT) == 0
    assert bp.changed_lines(bp.BEST_FIT, bp.WORST_FIT) >= 1


def test_holm():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_cost_estimate_positive():
    c, b = make_configs("pilot")
    rows = estimate(c, b, "gpt-4o-mini")
    assert rows[-1]["cost_usd"] > 0 and rows[-1]["queries"] > 0


def test_pipeline_smoke(tmp_path):
    c, b = make_configs("smoke")
    llm = CachedClient(MockLLM(0), str(tmp_path / "cache.jsonl"))
    runs = run_all(str(tmp_path), c, b, llm, workers=2, progress=False)
    assert len(runs) == len(c.algorithms) * 2 * 2 + 4 + 2
    files = write_all_tables(runs, str(tmp_path / "tables"), c, b)
    assert all((tmp_path / "tables" / f.split("/")[-1]).exists() for f in files)
    again = run_all(str(tmp_path), c, b, llm, workers=2, progress=False)
    assert len(again) == len(runs)  # resume: nothing re-run


def test_rounded_copies_are_not_edits():
    from llm_clonalg.operators import project_to_budget
    x = np.array([0.123456789, -1.98765432, 2.5])
    # the LLM saw x with 4 decimals, copied two coordinates and changed one
    c = np.array([0.1235, -1.9877, 2.6])
    lo, hi = -5 * np.ones(3), 5 * np.ones(3)
    out, ok = project_to_budget(x, c, np.full(3, 0.2), 1, lo, hi, tol=0.5e-4 * (1 + 1e-6))
    assert ok
    assert out[0] == x[0] and out[1] == x[1] and out[2] == 2.6


def test_changed_lines_ignores_docstrings_and_comments():
    from llm_clonalg.binpacking import BEST_FIT, changed_lines
    edited = ('def priority(item, bins):\n    """Best fit, slightly tweaked."""\n'
              '    # prefer tight bins\n    return -(bins - item) ** 2\n')
    assert changed_lines(BEST_FIT, edited) == 1
    only_doc = 'def priority(item, bins):\n    """New words."""\n    return -(bins - item)\n'
    assert changed_lines(BEST_FIT, only_doc) == 0


def test_rank_affinity_spreads_selected_parents():
    from llm_clonalg.operators import rank_affinity, mutation_intensity, normalized_affinity
    # four good parents plus one terrible random immigrant
    pop = np.array([1.0, 1.1, 1.2, 1.3, 1e6])
    assert np.all(normalized_affinity(pop)[:4] > 0.999)          # min-max squeezes them
    a = mutation_intensity(rank_affinity(pop[:4]), 3.0)
    assert np.isclose(a[0], np.exp(-3.0)) and np.isclose(a[-1], 1.0)
    tied = rank_affinity([4.75, 4.75, 4.75])
    assert np.allclose(tied, 0.5)


def test_cli_smoke_run_and_report(tmp_path):
    from llm_clonalg.__main__ import main
    out = str(tmp_path / "smoke")
    assert main(["run", "--profile", "smoke", "--out", out, "--workers", "2", "--heartbeat", "5"]) == 0
    assert main(["run", "--profile", "smoke", "--out", out, "--workers", "2"]) == 0  # resume: nothing left
    assert main(["report", "--profile", "smoke", "--out", out]) == 0
    assert (tmp_path / "smoke" / "paper" / "tables" / "friedman.tex").exists()


def test_random_budget_operator_stays_in_budget():
    from llm_clonalg.operators import RandomBudgetHypermutation
    rng = np.random.default_rng(0)
    lo, hi = -5 * np.ones(10), 5 * np.ones(10)
    parents = [rng.uniform(lo, hi) for _ in range(5)]
    f_norm = np.linspace(1, 0, 5)
    op = RandomBudgetHypermutation(rho=3.0, r_max=0.5)
    out = op(parents, list(range(5)), f_norm, 4, {"lower": lo, "upper": hi}, rng)
    alpha = mutation_intensity(f_norm, 3.0)
    for x, clones, a in zip(parents, out, alpha):
        k = max(1, int(np.ceil(a * 10)))
        for c in clones:
            delta = np.abs(c - x)
            assert np.count_nonzero(delta) <= k
            assert np.all(delta <= a * 0.5 * 10 + 1e-12)


@pytest.mark.parametrize("algo", ["DE", "CMA-ES", "RANDOM-BUDGET", "CLONALG@rho=1", "CLONALG@r_max=0.25"])
def test_control_algorithms_run(algo):
    from llm_clonalg.experiment import run_continuous
    cont, _ = make_configs("controls", continuous=dict(max_evals=300))
    rec = run_continuous(algo, 1, 5, 0, cont, None)
    assert rec["evals"] <= 300 and np.isfinite(rec["best_f"]) and rec["best_f"] < 50


def test_variant_parsing_and_memory_free_prompt():
    from llm_clonalg.experiment import is_llm_algorithm, split_variant
    assert split_variant("LLM-CLONALG@rho=1") == ("LLM-CLONALG", {"rho": 1.0})
    assert split_variant("CLONALG") == ("CLONALG", {})
    assert is_llm_algorithm("LLM-CLONALG@m=0") and not is_llm_algorithm("CLONALG@rho=5")
    op = LLMHypermutation(MockLLM(seed=0), n_memory=0)
    lo, hi = -5 * np.ones(3), 5 * np.ones(3)
    msgs, _ = op.build_messages([np.zeros(3)], [1.0], np.array([0.5]), 2,
                                {"lower": lo, "upper": hi, "memory": [(np.ones(3), 0.5)]})
    assert "Memory" not in msgs[1]["content"] and "memory" not in msgs[1]["content"]


def test_sensitivity_and_controls_profiles():
    c, b = make_configs("sensitivity")
    assert b is None and c.dims == (10,) and len(c.algorithms) == 10
    c, b = make_configs("controls")
    assert b is None and set(c.algorithms) == {"RANDOM-BUDGET", "DE", "CMA-ES"}


def test_memory_variant_shows_m_solutions():
    from llm_clonalg.experiment import run_continuous

    class Spy(MockLLM):
        longest = 0

        def complete(self, messages, meta=None):
            txt = messages[1]["content"]
            if "Memory" in txt:
                block = txt.split("Memory")[1].split("Antibodies")[0]
                Spy.longest = max(Spy.longest, sum(1 for l in block.splitlines() if ". x=" in l))
            return super().complete(messages, meta)

    cont, _ = make_configs("sensitivity", continuous=dict(max_evals=150))
    run_continuous("LLM-CLONALG@m=10", 1, 5, 0, cont, Spy(seed=0))
    assert Spy.longest == 10
