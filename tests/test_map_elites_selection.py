"""MAP-Elites selection / elimination / constraint-gate behavior."""

from datetime import datetime

from antomnievo.evolution_algorithm.features import FeatureSpec, default_feature_specs
from antomnievo.evolution_algorithm.map_elites import MapElitesEvolutionAlgorithm
from antomnievo.model.antomnievo_data import CandidateAcceptanceContext, CandidateDecision
from antomnievo.model.evaluation_result import EvaluationResult
from antomnievo.store.candidate_store import LocalCandidateStore


def _features() -> list[FeatureSpec]:
    """Fixed ranges keep cell coordinates deterministic in tests."""
    return [
        FeatureSpec(name="score", bins=5, value_range=(0.0, 1.0), scale="linear"),
        FeatureSpec(name="system.tokens", bins=3, value_range=(0.0, 12_000.0), scale="linear"),
        FeatureSpec(name="system.latency", bins=3, value_range=(0.0, 10.0), scale="linear"),
    ]

def _make_candidate(store: LocalCandidateStore, score: float, tokens: float, latency: float = 1.0) -> str:
    meta = store.create_root(state="pending")
    store.update_summary_scores(
        meta.candidate_id,
        [EvaluationResult(data_id="d1", metric_name="m", score=score, reason="test")],
    )
    store.update_summary_metrics(
        meta.candidate_id,
        {"system.tokens": tokens, "system.latency": latency},
    )
    return meta.candidate_id

def _context(
    parent_id: str,
    child_id: str,
    parent_tokens: float,
    child_tokens: float,
    parent_scores: list[float],
    child_scores: list[float],
    latency: float = 1.0,
) -> CandidateAcceptanceContext:
    return CandidateAcceptanceContext(
        parent_id=parent_id,
        child_id=child_id,
        parent_batch_scores=parent_scores,
        child_batch_scores=child_scores,
        improvement=sum(child_scores) - sum(parent_scores),
        threshold=0.0,
        parent_metrics={"system.tokens": parent_tokens, "system.latency": latency},
        child_metrics={"system.tokens": child_tokens, "system.latency": latency},
        batch_size=1,
    )

def test_default_grid_is_accuracy_x_latency_3x3():
    specs = default_feature_specs()
    assert [spec.name for spec in specs] == ["eval.accuracy", "system.latency"]
    assert [spec.bins for spec in specs] == [3, 3]

def test_select_without_scores_falls_back_to_uniform(tmp_path):
    store = LocalCandidateStore(str(tmp_path))
    ids = {store.create_root(state="pending").candidate_id for _ in range(3)}
    algorithm = MapElitesEvolutionAlgorithm(store, features=_features(), seed=1)

    selected = algorithm.select(num=2)

    assert len(selected) == len(set(selected)) == 2
    assert set(selected) <= ids

def test_select_returns_unique_candidates(tmp_path):
    """select() draws distinct archive elites — one per occupied cell."""
    store = LocalCandidateStore(str(tmp_path))
    ids = [
        _make_candidate(store, 0.9, 100),
        _make_candidate(store, 0.5, 5_000),
        _make_candidate(store, 0.4, 11_000),
    ]
    # Different cost bands -> different cells -> all three are archive elites.
    # Pareto filtering off so the cheap candidates stay selectable despite
    # losing on score+latency to the 0.9 candidate.
    algorithm = MapElitesEvolutionAlgorithm(
        store, features=_features(), pareto_filter_elites=False, seed=1
    )

    selected = algorithm.select(num=3)

    assert len(selected) == len(set(selected)) == 3
    assert set(selected) == set(ids)


def test_select_waits_when_all_elites_evolving(tmp_path):
    """Archive purity: no pending elite -> select() returns [] and the slot
    waits, rather than falling back to non-elite candidates."""
    store = LocalCandidateStore(str(tmp_path), cleanup_unavailable=False)
    winner = _make_candidate(store, 0.5, 5_000)
    loser = _make_candidate(store, 0.45, 5_000)  # same cell, dominated rank
    elite = _make_candidate(store, 0.9, 100)
    # elite_per_cell=1 so the loser is a plain non-elite (with the default 2
    # it would be archived as the cell's runner-up and thus selectable).
    algorithm = MapElitesEvolutionAlgorithm(
        store, features=_features(), elite_per_cell=1, seed=1
    )

    # Freeze both elites; only the same-cell loser stays pending.
    store.set_state(winner, "evolving")
    store.set_state(elite, "evolving")

    selected = algorithm.select(num=1)

    assert selected == []
    assert store.get_meta(loser).state == "pending"  # not chosen, not retired


def test_elite_per_cell_keeps_top_k(tmp_path):
    """elite_per_cell=2 archives both members of a cell instead of pruning
    the runner-up — the archive-native mutation-diversity mechanism."""
    store = LocalCandidateStore(str(tmp_path), cleanup_unavailable=False)
    first = _make_candidate(store, 0.5, 5_000)
    second = _make_candidate(store, 0.45, 5_000)
    third = _make_candidate(store, 0.40, 5_000)  # beyond elite_per_cell=2
    # Pareto filtering off: with it on, the dominated #2/#3 would be dropped
    # as elites regardless of per-cell rank.
    algorithm = MapElitesEvolutionAlgorithm(
        store, features=_features(), pareto_filter_elites=False, seed=1
    )

    eliminated = algorithm.eliminate()

    assert eliminated == [(third, f"non-elite in cell 2-1-0 (elite={first})")]
    assert store.get_meta(first).state == "pending"
    assert store.get_meta(second).state == "pending"
    assert store.get_meta(third).state == "unavailable"


def test_range_cache_converges_to_live_population(tmp_path):
    """Adaptive bounds follow the undominated survivors only: a DOMINATED
    outlier (lower score, higher latency) never stretches the range at all —
    it is Pareto-dropped before range resolution, so one infra-wipeout run
    cannot collapse the whole binning (the 2026-12-12 ¥40/case incident)."""
    store = LocalCandidateStore(str(tmp_path), cleanup_unavailable=False)
    fast = _make_candidate(store, 0.9, 100, latency=100.0)
    slow = _make_candidate(store, 0.5, 5_000, latency=400.0)  # dominated by fast
    features = [
        FeatureSpec(name="score", bins=3, value_range=(0.0, 1.0), scale="linear"),
        FeatureSpec(name="system.tokens", bins=3, value_range=(0.0, 12_000.0), scale="linear"),
        # adaptive range (no value_range) so the cache governs
        FeatureSpec(name="system.latency", bins=3, scale="linear"),
    ]
    algorithm = MapElitesEvolutionAlgorithm(store, features=features, seed=1)

    eliminated = algorithm.eliminate()
    # The dominated outlier is retired at the door...
    assert [cid for cid, _ in eliminated] == [slow]
    assert "dominated (pre-binning Pareto)" in eliminated[0][1]
    # ...therefore the live bound NEVER saw its 400s: survivors span 100s only
    # (resolve_range pads a single-point observation to a value-based margin).
    cached_lo, cached_hi = algorithm._range_cache["system.latency"]
    assert cached_lo == 100.0   # single survivor: min == max == 100
    assert cached_hi == 110.0  # value + 10% margin, NOT 400/430

    # A high-scorer that is NOT dominated still widens the bound normally.
    second = _make_candidate(store, 0.95, 200, latency=110.0)
    algorithm.eliminate()
    cached_lo, cached_hi = algorithm._range_cache["system.latency"]
    assert cached_lo == 99.0   # 100 - 10% margin (10 span * 0.1)
    assert cached_hi == 111.0  # 110 + 10% margin
    assert store.get_meta(fast).state == "pending"
    assert store.get_meta(second).state == "pending"


def test_eliminate_keeps_one_elite_per_cell(tmp_path):
    store = LocalCandidateStore(str(tmp_path), cleanup_unavailable=False)
    winner = _make_candidate(store, 0.5, 5_000)
    loser = _make_candidate(store, 0.45, 5_000)  # same score/cost cell as winner
    algorithm = MapElitesEvolutionAlgorithm(
        store, features=_features(), elite_per_cell=1
    )

    eliminated = algorithm.eliminate()

    assert [cid for cid, _ in eliminated] == [loser]
    assert store.get_meta(winner).state == "pending"
    assert store.get_meta(loser).state == "unavailable"

def test_eliminate_keeps_candidates_from_different_cost_bands(tmp_path):
    store = LocalCandidateStore(str(tmp_path))
    cheap = _make_candidate(store, 0.9, 100)
    mid = _make_candidate(store, 0.5, 5_000)
    expensive = _make_candidate(store, 0.4, 11_000)
    algorithm = MapElitesEvolutionAlgorithm(
        store,
        features=_features(),
        pareto_filter_elites=False,  # pure per-cell elitism, no dominance pruning
    )

    eliminated = algorithm.eliminate()

    assert eliminated == []
    for cid in (cheap, mid, expensive):
        assert store.get_meta(cid).state == "pending"

def test_pareto_filter_drops_dominated_cell_elite(tmp_path):
    store = LocalCandidateStore(str(tmp_path), cleanup_unavailable=False)
    high_score_high_latency = _make_candidate(store, 0.9, 100, latency=9.0)
    low_score_low_latency = _make_candidate(store, 0.5, 100, latency=1.0)
    dominated = _make_candidate(store, 0.2, 100, latency=9.5)  # high latency + low score
    algorithm = MapElitesEvolutionAlgorithm(
        store,
        features=_features(),
        pareto_filter_elites=True,
    )

    eliminated = algorithm.eliminate()

    assert [cid for cid, _ in eliminated] == [dominated]
    assert "dominated (pre-binning Pareto)" in eliminated[0][1]
    assert store.get_meta(high_score_high_latency).state == "pending"
    assert store.get_meta(low_score_low_latency).state == "pending"
    assert store.get_meta(dominated).state == "unavailable"

def test_pareto_filter_can_be_disabled(tmp_path):
    store = LocalCandidateStore(str(tmp_path), cleanup_unavailable=False)
    _make_candidate(store, 0.9, 100, latency=9.0)
    _make_candidate(store, 0.5, 100, latency=1.0)
    dominated = _make_candidate(store, 0.2, 100, latency=9.5)
    algorithm = MapElitesEvolutionAlgorithm(
        store,
        features=_features(),
        pareto_filter_elites=False,
    )

    eliminated = algorithm.eliminate()

    assert dominated not in [cid for cid, _ in eliminated]
    assert store.get_meta(dominated).state == "pending"

def test_constraint_rejects_over_budget_child(tmp_path):
    store = LocalCandidateStore(str(tmp_path))
    parent = _make_candidate(store, 0.8, 100)
    algorithm = MapElitesEvolutionAlgorithm(
        store,
        features=_features(),
        constraints={"system.tokens": ("<=", 5_000)},
        seed=1,
    )

    decision = algorithm.accept_candidate(
        _context(parent, "child", parent_tokens=100, child_tokens=11_000,
                 parent_scores=[0.8], child_scores=[0.8])
    )

    assert decision == CandidateDecision.REJECT

def test_constraint_does_not_deadlock_when_parent_also_violates(tmp_path):
    store = LocalCandidateStore(str(tmp_path))
    parent = _make_candidate(store, 0.8, 11_000)
    algorithm = MapElitesEvolutionAlgorithm(
        store,
        features=_features(),
        constraints={"system.tokens": ("<=", 5_000)},
        seed=1,
    )

    decision = algorithm.accept_candidate(
        _context(parent, "child", parent_tokens=11_000, child_tokens=9_000,
                 parent_scores=[0.8], child_scores=[0.8])
    )

    # Both violate: no hard reject. Without QD acceptance, the default score
    # gate decides.
    assert decision == CandidateDecision.DEFAULT

# ── eval.accuracy × latency grid (the default descriptor pair) ───────────

def _accuracy_features() -> list[FeatureSpec]:
    """The default raw-descriptor grid with fixed, deterministic ranges."""
    return [
        FeatureSpec(name="eval.accuracy", bins=3, value_range=(0.0, 1.0), scale="linear"),
        FeatureSpec(name="system.latency", bins=3, value_range=(0.0, 90.0), scale="linear"),
    ]

def _make_accuracy_candidate(
    store: LocalCandidateStore, score: float, accuracy: float, latency: float
) -> str:
    meta = store.create_root(state="pending")
    store.update_summary_scores(
        meta.candidate_id,
        [EvaluationResult(data_id="d1", metric_name="m", score=score, reason="test")],
    )
    store.update_summary_metrics(
        meta.candidate_id,
        {"eval.accuracy": accuracy, "system.latency": latency},
    )
    return meta.candidate_id

def test_eliminate_bins_by_eval_accuracy_not_avg_score(tmp_path):
    """The accuracy descriptor — not the (possibly fused) avg_score — decides
    the cell; same accuracy + latency lands in one cell and only the higher
    avg_score survives."""
    store = LocalCandidateStore(str(tmp_path), cleanup_unavailable=False)
    winner = _make_accuracy_candidate(store, score=0.8, accuracy=0.5, latency=30.0)
    loser = _make_accuracy_candidate(store, score=0.5, accuracy=0.5, latency=30.0)
    algorithm = MapElitesEvolutionAlgorithm(
        store, features=_accuracy_features(), elite_per_cell=1
    )

    eliminated = algorithm.eliminate()

    assert [cid for cid, _ in eliminated] == [loser]
    assert store.get_meta(winner).state == "pending"

def test_eliminate_keeps_different_accuracy_latency_niches(tmp_path):
    """Same avg_score, different (accuracy, latency) niches — per-cell
    elitism keeps both even though avg_score is identical."""
    store = LocalCandidateStore(str(tmp_path))
    fast_accurate = _make_accuracy_candidate(store, score=0.5, accuracy=0.9, latency=10.0)
    slow_sloppy = _make_accuracy_candidate(store, score=0.5, accuracy=0.1, latency=80.0)
    algorithm = MapElitesEvolutionAlgorithm(
        store,
        features=_accuracy_features(),
        pareto_filter_elites=False,  # pure per-cell elitism
    )

    eliminated = algorithm.eliminate()

    assert eliminated == []
    assert store.get_meta(fast_accurate).state == "pending"
    assert store.get_meta(slow_sloppy).state == "pending"

def test_missing_eval_accuracy_is_unbinned_and_eliminated(tmp_path):
    """A candidate without the accuracy metric cannot be placed on the grid;
    it is eliminated once a binned candidate exists."""
    store = LocalCandidateStore(str(tmp_path), cleanup_unavailable=False)
    binned = _make_accuracy_candidate(store, score=0.5, accuracy=0.5, latency=30.0)
    meta = store.create_root(state="pending")
    # Score below the binned candidate's: an unbinned global best is protected
    # by eliminate(), so we isolate the unbinned-elimination path here.
    store.update_summary_scores(
        meta.candidate_id,
        [EvaluationResult(data_id="d1", metric_name="m", score=0.4, reason="test")],
    )
    store.update_summary_metrics(meta.candidate_id, {"system.latency": 30.0})
    unbinned = meta.candidate_id
    algorithm = MapElitesEvolutionAlgorithm(
        store, features=_accuracy_features(), elite_per_cell=1
    )

    eliminated = algorithm.eliminate()

    assert [cid for cid, _ in eliminated] == [unbinned]
    assert "unbinned" in eliminated[0][1]
    assert store.get_meta(binned).state == "pending"


def _make_cost_candidate(store, score, cost_yuan, tokens=100.0, latency=1.0):
    meta = store.create_root(state="pending")
    store.update_summary_scores(
        meta.candidate_id,
        [EvaluationResult(data_id="d1", metric_name="m", score=score, reason="test")],
    )
    store.update_summary_metrics(
        meta.candidate_id,
        {"system.tokens": tokens, "system.latency": latency, "eval.cost_yuan": cost_yuan},
    )
    return meta.candidate_id


def _anchor_global_best(store):
    """A strictly better candidate in its own cell so the dominated elite
    below is NOT also the global best (eliminate() never retires that)."""
    meta = store.create_root(state="pending")
    store.update_summary_scores(
        meta.candidate_id,
        [EvaluationResult(data_id="d1", metric_name="m", score=1.0, reason="test")],
    )
    store.update_summary_metrics(
        meta.candidate_id, {"system.tokens": 6_000.0, "system.latency": 5.0},
    )
    return meta.candidate_id


def test_pareto_filter_uses_declared_descriptor_direction(tmp_path):
    """higher_is_better=False on the descriptor: same score, more spend
    -> dominated. With the direction missing (or wrong) the filter would
    keep the expensive elite and invert the accuracy-vs-cost trade-off."""
    store = LocalCandidateStore(str(tmp_path), cleanup_unavailable=False)
    _anchor_global_best(store)
    cheap = _make_cost_candidate(store, 0.9, 1.0)
    dominated = _make_cost_candidate(store, 0.9, 5.0)
    features = _features() + [
        FeatureSpec(name="eval.cost_yuan", bins=3, scale="log", higher_is_better=False),
    ]
    algorithm = MapElitesEvolutionAlgorithm(
        store, features=features, pareto_filter_elites=True,
    )

    eliminated = algorithm.eliminate()

    assert [cid for cid, _ in eliminated] == [dominated]
    assert "dominated (pre-binning Pareto)" in eliminated[0][1]
    assert store.get_meta(cheap).state == "pending"


def test_undeclared_direction_keeps_expensive_elite_dominated_by_default(tmp_path):
    """Without a declared direction an unknown metric name defaults to
    higher-is-better, so with equal scores the EXPENSIVE elite dominates
    and the cheap one is retired — the exact failure the declared
    direction exists to prevent."""
    store = LocalCandidateStore(str(tmp_path), cleanup_unavailable=False)
    _anchor_global_best(store)
    cheap = _make_cost_candidate(store, 0.9, 1.0)
    expensive = _make_cost_candidate(store, 0.9, 5.0)
    features = _features() + [
        FeatureSpec(name="eval.cost_yuan", bins=3, scale="log"),
    ]
    algorithm = MapElitesEvolutionAlgorithm(
        store, features=features, pareto_filter_elites=True,
    )

    eliminated = algorithm.eliminate()

    assert [cid for cid, _ in eliminated] == [cheap]
    assert store.get_meta(expensive).state == "pending"


def test_nongrid_spec_joins_pareto_filter_but_not_grid(tmp_path):
    """grid=False: the spec still enters the Pareto comparison (here
    accuracy higher-is-better retires the less accurate same-cost elite)
    but the grid stays cost-only — both elites share one cell and
    feature_dimensions lists no accuracy axis."""
    store = LocalCandidateStore(str(tmp_path), cleanup_unavailable=False)
    _anchor_global_best(store)
    accurate = _make_cost_candidate(store, 0.51, 1.0)
    inaccurate = _make_cost_candidate(store, 0.50, 1.0)  # same spend cell
    features = [
        FeatureSpec(name="eval.cost_yuan", bins=3, scale="log", higher_is_better=False),
        FeatureSpec(name="eval.accuracy", higher_is_better=True, grid=False),
    ]
    store.update_summary_metrics(accurate, {"eval.accuracy": 1.0, "eval.cost_yuan": 1.0})
    store.update_summary_metrics(inaccurate, {"eval.accuracy": 0.0, "eval.cost_yuan": 1.0})
    algorithm = MapElitesEvolutionAlgorithm(store, features=features, pareto_filter_elites=True)

    # Same cost value -> same cell, regardless of the accuracy difference.
    eliminated = algorithm.eliminate()

    assert [cid for cid, _ in eliminated] == [inaccurate]
    assert algorithm.feature_dimensions == ["eval.cost_yuan"]
    assert store.get_meta(accurate).state == "pending"


def test_quality_gate_retires_zero_measurements_before_pareto(tmp_path):
    """A broken measurement (zero cost or zero accuracy across a full set)
    is retired BEFORE Pareto/binning — a ¥0 phantom is unbeatable on the
    cost axis, so waiting for Pareto would never remove it."""
    store = LocalCandidateStore(str(tmp_path), cleanup_unavailable=False)
    # A strictly better real candidate keeps the zero measurements off the
    # global-best protection (eliminate() never retires the global best).
    healthy = _make_cost_candidate(store, 1.0, 2.0)
    phantom = _make_cost_candidate(store, 0.9, 0.0)  # "cheapest ever", all zero
    zero_acc = _make_cost_candidate(store, 0.5, 3.0)  # real cost...
    store.update_summary_metrics(  # ...but measured accuracy of zero
        zero_acc, {"eval.accuracy": 0.0},
    )
    features = _features() + [
        FeatureSpec(name="eval.cost_yuan", bins=3, scale="linear", higher_is_better=False),
        FeatureSpec(name="eval.accuracy", bins=3, scale="linear"),
    ]
    algorithm = MapElitesEvolutionAlgorithm(
        store, features=features, zero_is_broken=("eval.cost_yuan", "eval.accuracy"), seed=1
    )

    eliminated = algorithm.eliminate()

    ids = [cid for cid, _ in eliminated]
    reasons = {cid: reason for cid, reason in eliminated}
    assert sorted(ids) == sorted([phantom, zero_acc])
    assert "quality gate (zero measurement)" in reasons[phantom]
    assert "quality gate (zero measurement)" in reasons[zero_acc]
    assert store.get_meta(healthy).state == "pending"
    assert store.get_meta(phantom).state == "unavailable"


def test_quality_gate_is_off_unless_configured(tmp_path):
    """An all-wrong validation run scores a real accuracy of zero. With no
    metric configured it is a poor candidate, not a broken measurement."""
    store = LocalCandidateStore(str(tmp_path), cleanup_unavailable=False)
    wrong = _make_cost_candidate(store, 0.4, 3.0)
    store.update_summary_metrics(wrong, {"eval.accuracy": 0.0})
    features = _features() + [FeatureSpec(name="eval.accuracy", bins=3, scale="linear")]
    algorithm = MapElitesEvolutionAlgorithm(store, features=features, seed=1)

    assert algorithm.eliminate() == []
    assert store.get_meta(wrong).state == "pending"


def test_quality_gate_uses_the_configured_metrics(tmp_path):
    """Only the metrics named for this task are treated as broken at zero.
    The global best is never retired, so it is the candidate with real tokens."""
    store = LocalCandidateStore(str(tmp_path), cleanup_unavailable=False)
    no_tokens = _make_candidate(store, 0.5, 0.0)
    zero_acc = _make_cost_candidate(store, 0.7, 3.0)
    store.update_summary_metrics(zero_acc, {"eval.accuracy": 0.0})
    features = _features() + [FeatureSpec(name="eval.accuracy", bins=3, scale="linear")]
    algorithm = MapElitesEvolutionAlgorithm(
        store, features=features, zero_is_broken=("system.tokens",), seed=1
    )

    assert algorithm.eliminate() == [(no_tokens, "quality gate (zero measurement)")]
    assert store.get_meta(zero_acc).state == "pending"


# ── hard-constraint ordering, reflection gate, and feasible-first fallback ─


def _make_constrained_candidate(
    store: LocalCandidateStore,
    score: float,
    accuracy: float,
    latency: float,
    tokens: float,
) -> str:
    cid = _make_accuracy_candidate(store, score=score, accuracy=accuracy, latency=latency)
    store.update_summary_metrics(
        cid,
        {"eval.accuracy": accuracy, "system.latency": latency, "system.tokens": tokens},
    )
    return cid


def test_infeasible_candidate_cannot_dominate_feasible_elite_or_steal_best(tmp_path):
    """Over-budget candidates must be partitioned out BEFORE Pareto filtering,
    adaptive range resolution, cell archiving, and global-best selection."""
    store = LocalCandidateStore(str(tmp_path), cleanup_unavailable=False)
    feasible = _make_constrained_candidate(store, score=0.80, accuracy=0.80, latency=20.0, tokens=4_000.0)
    infeasible = _make_constrained_candidate(store, score=0.95, accuracy=0.95, latency=10.0, tokens=50_000.0)

    # Adaptive latency range (no value_range) + off-grid token constraint.
    features = [
        FeatureSpec(name="eval.accuracy", bins=3, value_range=(0.0, 1.0), scale="linear"),
        FeatureSpec(name="system.latency", bins=3, scale="linear"),
    ]
    algorithm = MapElitesEvolutionAlgorithm(
        store,
        features=features,
        constraints={"system.tokens": ("<=", 5_000.0)},
        pareto_filter_elites=True,
        seed=1,
    )

    eliminated = algorithm.eliminate()

    assert eliminated == [(infeasible, "violates cost constraint")]
    assert store.get_meta(feasible).state == "pending"
    assert store.get_meta(infeasible).state == "unavailable"
    # Adaptive range only saw the feasible survivor (20.0), not infeasible (10.0).
    assert algorithm._range_cache["system.latency"][0] == 20.0
    assert algorithm.select(1) == [feasible]


def test_infeasible_candidate_cannot_displace_feasible_cell_member(tmp_path):
    """Within the same cell (elite_per_cell=1), a higher-scoring infeasible
    candidate must not displace a feasible member and leave the cell empty."""
    store = LocalCandidateStore(str(tmp_path), cleanup_unavailable=False)
    feasible = _make_constrained_candidate(store, score=0.70, accuracy=0.70, latency=30.0, tokens=3_000.0)
    infeasible = _make_constrained_candidate(store, score=0.90, accuracy=0.70, latency=30.0, tokens=50_000.0)

    algorithm = MapElitesEvolutionAlgorithm(
        store,
        features=_accuracy_features(),
        constraints={"system.tokens": ("<=", 5_000.0)},
        elite_per_cell=1,
        pareto_filter_elites=False,
        seed=1,
    )

    eliminated = algorithm.eliminate()

    assert eliminated == [(infeasible, "violates cost constraint")]
    assert store.get_meta(feasible).state == "pending"
    assert algorithm.select(1) == [feasible]


def test_select_ignores_infeasible_evolving_candidate_dominating_pending(tmp_path):
    """An evolving over-budget candidate must not Pareto-dominate a feasible
    pending elite inside select()."""
    store = LocalCandidateStore(str(tmp_path), cleanup_unavailable=False)
    feasible = _make_constrained_candidate(store, score=0.75, accuracy=0.75, latency=25.0, tokens=3_000.0)
    infeasible = _make_constrained_candidate(store, score=0.95, accuracy=0.95, latency=10.0, tokens=50_000.0)
    store.set_state(infeasible, "evolving")

    algorithm = MapElitesEvolutionAlgorithm(
        store,
        features=_accuracy_features(),
        constraints={"system.tokens": ("<=", 5_000.0)},
        pareto_filter_elites=True,
        seed=1,
    )

    assert algorithm.select(1) == [feasible]


def test_eliminate_retires_infeasible_pending_while_feasible_elite_evolving(tmp_path):
    """When a feasible elite is evolving, an infeasible pending candidate must
    not be kept as a fallback in eliminate() or selected by select()."""
    store = LocalCandidateStore(str(tmp_path), cleanup_unavailable=False)
    feasible = _make_candidate(store, score=0.70, tokens=3_000.0)
    infeasible = _make_candidate(store, score=0.95, tokens=50_000.0)
    store.set_state(feasible, "evolving")

    algorithm = MapElitesEvolutionAlgorithm(
        store,
        features=_features(),
        constraints={"system.tokens": ("<=", 5_000.0)},
        seed=1,
    )

    assert algorithm.select(1) == []
    eliminated = algorithm.eliminate()
    assert eliminated == [(infeasible, "violates cost constraint")]
    assert store.get_meta(feasible).state == "evolving"
    assert store.get_meta(infeasible).state == "unavailable"


def test_all_infeasible_population_stays_selectable_until_feasible_arrives(tmp_path, caplog):
    """When every alive candidate violates a constraint (e.g. an over-budget
    root), select() must still pick it rather than deadlocking at iter 0; once
    a feasible child arrives, eliminate() retires the violating root."""
    store = LocalCandidateStore(str(tmp_path), cleanup_unavailable=False)
    root = _make_candidate(store, score=0.80, tokens=11_000.0)
    algorithm = MapElitesEvolutionAlgorithm(
        store,
        features=_features(),
        constraints={"system.tokens": ("<=", 5_000.0)},
        seed=1,
    )

    with caplog.at_level("INFO"):
        assert algorithm.select(1) == [root]
    assert f"MAP-Elites skips {root}" not in caplog.text

    feasible_child = _make_candidate(store, score=0.70, tokens=3_000.0)
    eliminated = algorithm.eliminate()
    assert eliminated == [(root, "violates cost constraint")]
    assert algorithm.select(1) == [feasible_child]


def test_all_infeasible_elimination_reports_niche_reason_not_constraint_reason(tmp_path):
    """When every alive candidate violates constraints (fallback mode), a loser
    in the same cell is retired for being non-elite rather than misreported as
    'violates cost constraint' while its equally violating winner survives."""
    store = LocalCandidateStore(str(tmp_path), cleanup_unavailable=False)
    winner = _make_candidate(store, score=0.78, tokens=11_000.0)
    loser = _make_candidate(store, score=0.72, tokens=11_000.0)  # same cell
    algorithm = MapElitesEvolutionAlgorithm(
        store,
        features=_features(),
        constraints={"system.tokens": ("<=", 5_000.0)},
        elite_per_cell=1,
        pareto_filter_elites=False,
        seed=1,
    )

    eliminated = algorithm.eliminate()

    assert len(eliminated) == 1
    assert eliminated[0][0] == loser
    assert eliminated[0][1].startswith("non-elite in cell")
    assert store.get_meta(winner).state == "pending"


# ── archive capacity trimming (max_candidate_num) ───────────────────────


def test_capacity_trim_drops_cell_runners_up_before_cell_champions(tmp_path):
    """When archive elites exceed max_candidate_num, within-cell runners-up
    are trimmed before any cell champion so occupied niches stay covered."""
    store = LocalCandidateStore(str(tmp_path), cleanup_unavailable=False)
    # 5 Pareto non-dominated elites across 3 (accuracy, latency) cells:
    # cell 2-2 (high accuracy, slow): champion + runner-up
    c_hi_1 = _make_accuracy_candidate(store, score=0.95, accuracy=0.95, latency=80.0)
    c_hi_2 = _make_accuracy_candidate(store, score=0.92, accuracy=0.88, latency=65.0)
    # cell 1-1 (mid accuracy, mid latency): champion + runner-up
    c_mid_1 = _make_accuracy_candidate(store, score=0.85, accuracy=0.60, latency=55.0)
    c_mid_2 = _make_accuracy_candidate(store, score=0.82, accuracy=0.50, latency=40.0)
    # cell 0-0 (low accuracy, fast): sole champion with the lowest overall score
    c_lo_1 = _make_accuracy_candidate(store, score=0.70, accuracy=0.25, latency=10.0)

    algorithm = MapElitesEvolutionAlgorithm(
        store,
        features=_accuracy_features(),
        max_candidate_num=3,
        elite_per_cell=2,
        pareto_filter_elites=True,
        seed=1,
    )

    eliminated = algorithm.eliminate()
    reasons = dict(eliminated)

    assert set(reasons) == {c_hi_2, c_mid_2}
    for cid in (c_hi_2, c_mid_2):
        assert reasons[cid].startswith("capacity trim (max_candidate_num=3")
        assert store.get_meta(cid).state == "unavailable"
    # All 3 niches survive even though c_lo_1 has a lower score than both trimmed runners-up.
    for cid in (c_hi_1, c_mid_1, c_lo_1):
        assert store.get_meta(cid).state == "pending"
    assert set(algorithm.select(num=3)) == {c_hi_1, c_mid_1, c_lo_1}


def test_capacity_trim_evicts_lowest_scoring_runners_up_first(tmp_path):
    """Within the runner-up tier, lower-scoring runners-up are evicted first."""
    store = LocalCandidateStore(str(tmp_path), cleanup_unavailable=False)
    c_hi_1 = _make_accuracy_candidate(store, score=0.95, accuracy=0.95, latency=80.0)
    c_hi_2 = _make_accuracy_candidate(store, score=0.92, accuracy=0.88, latency=65.0)
    c_mid_1 = _make_accuracy_candidate(store, score=0.85, accuracy=0.60, latency=55.0)
    c_mid_2 = _make_accuracy_candidate(store, score=0.82, accuracy=0.50, latency=40.0)
    c_lo_1 = _make_accuracy_candidate(store, score=0.70, accuracy=0.25, latency=10.0)

    algorithm = MapElitesEvolutionAlgorithm(
        store,
        features=_accuracy_features(),
        max_candidate_num=4,
        elite_per_cell=2,
        pareto_filter_elites=True,
        seed=1,
    )

    eliminated = algorithm.eliminate()

    assert len(eliminated) == 1
    assert eliminated[0][0] == c_mid_2
    assert eliminated[0][1].startswith("capacity trim (max_candidate_num=4")
    for cid in (c_hi_1, c_hi_2, c_mid_1, c_lo_1):
        assert store.get_meta(cid).state == "pending"


def test_capacity_trim_drops_lowest_cell_champions_when_cells_exceed_cap(tmp_path):
    """Once every cell is down to its champion, capacity trim evicts the
    lowest-scoring non-best champions."""
    store = LocalCandidateStore(str(tmp_path), cleanup_unavailable=False)
    c1 = _make_accuracy_candidate(store, score=0.95, accuracy=0.90, latency=80.0)
    c2 = _make_accuracy_candidate(store, score=0.85, accuracy=0.60, latency=50.0)
    c3 = _make_accuracy_candidate(store, score=0.75, accuracy=0.30, latency=20.0)
    c4 = _make_accuracy_candidate(store, score=0.65, accuracy=0.90, latency=20.0)

    algorithm = MapElitesEvolutionAlgorithm(
        store,
        features=_accuracy_features(),
        max_candidate_num=2,
        elite_per_cell=1,
        pareto_filter_elites=False,
        seed=1,
    )

    eliminated = algorithm.eliminate()
    reasons = dict(eliminated)

    assert set(reasons) == {c3, c4}
    for cid in (c3, c4):
        assert reasons[cid].startswith("capacity trim (max_candidate_num=2")
    assert {m.candidate_id for m in store.get_pool_by_state("pending")} == {c1, c2}
    assert set(algorithm.select(num=2)) == {c1, c2}


def test_capacity_trim_protects_unbinned_global_best_and_clamps_non_positive_cap(tmp_path):
    """The global best is never evicted even when unbinned or when
    max_candidate_num <= 1."""
    store = LocalCandidateStore(str(tmp_path), cleanup_unavailable=False)
    c1 = _make_accuracy_candidate(store, score=0.80, accuracy=0.90, latency=80.0)
    c2 = _make_accuracy_candidate(store, score=0.60, accuracy=0.20, latency=10.0)
    # Unbinned global best (missing eval.accuracy).
    best_meta = store.create_root(state="pending")
    store.update_summary_scores(
        best_meta.candidate_id,
        [EvaluationResult(data_id="d1", metric_name="m", score=0.99, reason="test")],
    )
    store.update_summary_metrics(best_meta.candidate_id, {"system.latency": 30.0})
    unbinned_best = best_meta.candidate_id

    alg_cap2 = MapElitesEvolutionAlgorithm(
        store,
        features=_accuracy_features(),
        max_candidate_num=2,
        elite_per_cell=1,
        pareto_filter_elites=False,
        seed=1,
    )
    eliminated = alg_cap2.eliminate()
    assert [cid for cid, _ in eliminated] == [c2]
    assert eliminated[0][1].startswith("capacity trim (max_candidate_num=2")
    assert {m.candidate_id for m in store.get_pool_by_state("pending")} == {unbinned_best, c1}

    alg_cap0 = MapElitesEvolutionAlgorithm(
        store,
        features=_accuracy_features(),
        max_candidate_num=0,
        elite_per_cell=1,
        pareto_filter_elites=False,
        seed=1,
    )
    assert alg_cap0.max_candidate_num == 1
    eliminated_cap0 = alg_cap0.eliminate()
    assert [cid for cid, _ in eliminated_cap0] == [c1]
    assert eliminated_cap0[0][1].startswith("capacity trim (max_candidate_num=1")
    assert {m.candidate_id for m in store.get_pool_by_state("pending")} == {unbinned_best}


def test_capacity_trim_does_not_sacrifice_strong_pending_for_weak_evolving(tmp_path):
    """Consistent with ParetoFrontier, a weak evolving elite loses its capacity
    slot without forcing a stronger pending elite out; it is retired once it
    returns to pending."""
    store = LocalCandidateStore(str(tmp_path), cleanup_unavailable=False)
    strong_best = _make_accuracy_candidate(store, score=0.95, accuracy=0.90, latency=80.0)
    strong_pending = _make_accuracy_candidate(store, score=0.85, accuracy=0.60, latency=50.0)
    weak_evolving = _make_accuracy_candidate(store, score=0.60, accuracy=0.20, latency=10.0)
    store.set_state(weak_evolving, "evolving")

    algorithm = MapElitesEvolutionAlgorithm(
        store,
        features=_accuracy_features(),
        max_candidate_num=2,
        elite_per_cell=1,
        pareto_filter_elites=False,
        seed=1,
    )

    assert algorithm.eliminate() == []
    assert store.get_meta(strong_best).state == "pending"
    assert store.get_meta(strong_pending).state == "pending"
    assert store.get_meta(weak_evolving).state == "evolving"

    # Once the evolving slot finishes and returns to pending, it is retired.
    store.set_state(weak_evolving, "pending")
    eliminated = algorithm.eliminate()
    assert len(eliminated) == 1
    assert eliminated[0][0] == weak_evolving
    assert eliminated[0][1].startswith("capacity trim (max_candidate_num=2")
    assert {m.candidate_id for m in store.get_pool_by_state("pending")} == {
        strong_best,
        strong_pending,
    }


def test_capacity_trim_retires_weak_pending_while_stronger_elites_evolving(tmp_path):
    """When stronger elites are evolving and fill max_candidate_num, a weaker
    pending elite is retired immediately without triggering empty-pool fallback."""
    store = LocalCandidateStore(str(tmp_path), cleanup_unavailable=False)
    e1 = _make_accuracy_candidate(store, score=0.95, accuracy=0.90, latency=80.0)
    e2 = _make_accuracy_candidate(store, score=0.85, accuracy=0.60, latency=50.0)
    weak_pending = _make_accuracy_candidate(store, score=0.60, accuracy=0.20, latency=10.0)
    store.set_state(e1, "evolving")
    store.set_state(e2, "evolving")

    algorithm = MapElitesEvolutionAlgorithm(
        store,
        features=_accuracy_features(),
        max_candidate_num=2,
        elite_per_cell=1,
        pareto_filter_elites=False,
        seed=1,
    )

    eliminated = algorithm.eliminate()
    assert len(eliminated) == 1
    assert eliminated[0][0] == weak_pending
    assert eliminated[0][1].startswith("capacity trim (max_candidate_num=2")
    assert store.get_meta(weak_pending).state == "unavailable"
    assert {m.candidate_id for m in store.get_pool_by_state("evolving")} == {e1, e2}


def test_capacity_trim_tiebreaks_by_generation_then_created_at(tmp_path):
    """On equal avg_score, capacity trim evicts the shallower-generation
    candidate first, then the older created_at timestamp, matching _archive()
    and ParetoFrontier tiebreaking."""
    store = LocalCandidateStore(str(tmp_path), cleanup_unavailable=False)
    best = _make_accuracy_candidate(store, score=0.95, accuracy=0.90, latency=80.0)
    first_shallow = _make_accuracy_candidate(store, score=0.70, accuracy=0.60, latency=50.0)
    second_shallow = _make_accuracy_candidate(store, score=0.70, accuracy=0.90, latency=20.0)
    # Give the lexicographically larger id the older timestamp so eviction cannot
    # accidentally pass via the final candidate_id tiebreaker.
    older_shallow, newer_shallow = sorted((first_shallow, second_shallow), reverse=True)

    older_meta = store.get_meta(older_shallow)
    newer_meta = store.get_meta(newer_shallow)
    assert older_meta is not None and newer_meta is not None
    older_meta.created_at = datetime(2026, 1, 1, 0, 0, 0)
    newer_meta.created_at = datetime(2026, 1, 2, 0, 0, 0)
    store.save_meta(older_shallow, older_meta)
    store.save_meta(newer_shallow, newer_meta)

    deeper_meta = store.create_child(best, state="pending")
    assert deeper_meta is not None and deeper_meta.generation == 1
    deeper_meta.created_at = datetime(2025, 12, 31, 0, 0, 0)  # older, but deeper generation
    store.save_meta(deeper_meta.candidate_id, deeper_meta)
    store.update_summary_scores(
        deeper_meta.candidate_id,
        [EvaluationResult(data_id="d1", metric_name="m", score=0.70, reason="test")],
    )
    store.update_summary_metrics(
        deeper_meta.candidate_id,
        {"eval.accuracy": 0.20, "system.latency": 10.0},
    )
    deeper = deeper_meta.candidate_id

    # Step 1 (cap=3): both shallow roots tie on score & generation=0 -> older_shallow evicted first.
    alg_cap3 = MapElitesEvolutionAlgorithm(
        store,
        features=_accuracy_features(),
        max_candidate_num=3,
        elite_per_cell=1,
        pareto_filter_elites=False,
        seed=1,
    )
    eliminated_first = alg_cap3.eliminate()
    assert [cid for cid, _ in eliminated_first] == [older_shallow]
    assert eliminated_first[0][1].startswith("capacity trim (max_candidate_num=3")
    assert {m.candidate_id for m in store.get_pool_by_state("pending")} == {
        best,
        newer_shallow,
        deeper,
    }

    # Step 2 (cap=2): newer_shallow (gen=0, newer) vs deeper (gen=1, older) -> gen=0 evicted first.
    alg_cap2 = MapElitesEvolutionAlgorithm(
        store,
        features=_accuracy_features(),
        max_candidate_num=2,
        elite_per_cell=1,
        pareto_filter_elites=False,
        seed=1,
    )
    eliminated_second = alg_cap2.eliminate()
    assert [cid for cid, _ in eliminated_second] == [newer_shallow]
    assert eliminated_second[0][1].startswith("capacity trim (max_candidate_num=2")
    assert {m.candidate_id for m in store.get_pool_by_state("pending")} == {best, deeper}


def test_capacity_trim_noop_at_exact_limit(tmp_path):
    """When elite count equals max_candidate_num, nothing is trimmed."""
    store = LocalCandidateStore(str(tmp_path), cleanup_unavailable=False)
    c1 = _make_accuracy_candidate(store, score=0.95, accuracy=0.95, latency=80.0)
    c2 = _make_accuracy_candidate(store, score=0.92, accuracy=0.88, latency=65.0)
    c3 = _make_accuracy_candidate(store, score=0.70, accuracy=0.25, latency=10.0)

    algorithm = MapElitesEvolutionAlgorithm(
        store,
        features=_accuracy_features(),
        max_candidate_num=3,
        elite_per_cell=2,
        pareto_filter_elites=True,
        seed=1,
    )

    assert algorithm.eliminate() == []
    assert {m.candidate_id for m in store.get_pool_by_state("pending")} == {c1, c2, c3}


def test_capacity_trim_distinguishes_constraint_non_elite_and_trim_reasons(tmp_path):
    """In a single eliminate() pass with constraints, per-cell overflow, and
    archive capacity overflow, each retired candidate receives its exact reason."""
    store = LocalCandidateStore(str(tmp_path), cleanup_unavailable=False)
    c_hi_1 = _make_constrained_candidate(store, score=0.95, accuracy=0.90, latency=80.0, tokens=2_000.0)
    c_hi_2 = _make_constrained_candidate(store, score=0.85, accuracy=0.90, latency=80.0, tokens=2_000.0)
    c_hi_3 = _make_constrained_candidate(store, score=0.75, accuracy=0.90, latency=80.0, tokens=2_000.0)
    c_lo_1 = _make_constrained_candidate(store, score=0.60, accuracy=0.20, latency=10.0, tokens=2_000.0)
    over_budget = _make_constrained_candidate(
        store, score=0.99, accuracy=0.95, latency=5.0, tokens=50_000.0
    )

    algorithm = MapElitesEvolutionAlgorithm(
        store,
        features=_accuracy_features(),
        constraints={"system.tokens": ("<=", 5_000.0)},
        max_candidate_num=2,
        elite_per_cell=2,
        pareto_filter_elites=False,
        seed=1,
    )

    reasons = dict(algorithm.eliminate())

    assert set(reasons) == {over_budget, c_hi_3, c_hi_2}
    assert reasons[over_budget] == "violates cost constraint"
    assert reasons[c_hi_3] == f"non-elite in cell 2-2 (elite={c_hi_1})"
    assert reasons[c_hi_2] == "capacity trim (max_candidate_num=2, avg_score=0.8500)"
    assert {m.candidate_id for m in store.get_pool_by_state("pending")} == {c_hi_1, c_lo_1}
