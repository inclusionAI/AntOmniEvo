"""MAP-Elites evolution algorithm: an archive of per-niche elites.

Unlike ``ParetoFrontierEvolutionAlgorithm``, which keeps globally
non-dominated candidates, this algorithm keeps the top-``elite_per_cell``
candidates in every cell of a behavior-descriptor grid. A lower-scoring
candidate that occupies a new niche (e.g. a cheaper latency band) survives,
which preserves diversity and prevents the search from collapsing onto one
strategy.

The grid is built from ``FeatureSpec`` dimensions, e.g.:

    eval.accuracy x system.latency   (3 x 3)

Every dimension is a *behavior descriptor*: it decides where a candidate
lands, not whether it is "better". Fitness is always ``CandidateSummary.
avg_score`` (the task-defined score, possibly a fusion of several metrics),
which ranks candidates *within* a cell. So the descriptors on the grid should
be raw, interpretable signals — not the fused score itself, which would be
collinear with a latency dimension.

POPULATION = ARCHIVE. Following the original MAP-Elites design (Mouret &
Clune 2014), the live population IS the archive: only cell elites (plus the
global best) survive ``eliminate()``. There is no non-elite "pool fill" —
newly accepted children are either promoted to their cell's elite ranks on
the next ``eliminate()`` or retired. Consequences:

- Slots wait when every elite is busy: ``select()`` returns ``[]`` when no
  pending archive elite exists. Slot idling is the price of archive purity;
  throughput is tuned via ``elite_per_cell`` and grid resolution, not by
  keeping dominated spares.
- Mutation diversity comes from ``elite_per_cell > 1``: the second and third
  best of a niche are archived too, so the selection operator can start from
  a sub-optimal-but-different variant instead of only the cell champion.

RANGE CONVERGENCE. Adaptive ranges track the live population: each call
shrinks the cached bounds toward the observed min/max (with a 10% margin)
while still expanding when a new extreme arrives. Without the shrink, dead
outliers (e.g. a 381s candidate from generation 2) pin the bounds forever and
the whole grid collapses into one cell once the population moves on.

NAMING MAP — the similar-looking methods answer different questions:

    select()                         Who should we mutate next?
    eliminate()                      Who leaves the population after this slot?
    accept_candidate(ctx)            Is the freshly proposed child worth a
                                     validation rollout? (BEFORE val)
    is_reflection_result_acceptable  Does the reflection winner respect hard
                                     constraints? (BEFORE val)

    _compute_values                  raw descriptor values per candidate
    _resolve_ranges                  low/high bounds per dimension
    _cells                           raw values -> cell key
    _archive                         cell key -> top-k elite candidate ids
    _trim_to_capacity                enforce max_candidate_num (runners-up first)
    _violates_constraints            does a metric map break a hard budget?
    _is_feasible                     does a candidate satisfy hard constraints?

Selection mixes three modes, all over archive elites:

- exploration:   uniform over occupied cells, then uniform within the cell
- exploitation:  uniform over all archive elites
- illumination:  weighted toward elites of under-visited cells

``accept_candidate`` is used only for hard ``constraints``: a child that breaks
a budget the parent respected is rejected before paying for a val rollout. It
does not widen the score gate — quality-diversity comes from the archive
keeping elites per niche, not from accepting score-losing children.
"""

from __future__ import annotations

import logging
import random
from datetime import datetime

from antomnievo.evolution_algorithm.features import (
    CandidateContext,
    FeatureSpec,
    compute_bin,
    default_feature_specs,
    feature_value,
    resolve_range,
)
from antomnievo.interface.candidate_store import CandidateStore
from antomnievo.interface.evolution_algorithm import EvolutionAlgorithm
from antomnievo.model.antomnievo_data import (
    SCORE_EPS,
    CandidateAcceptanceContext,
    CandidateDecision,
)
from antomnievo.model.candidate_data import CandidateMeta, CandidateSummary

logger = logging.getLogger(__name__)

_UNBINNED = "__unbinned__"

# How much slack the converging range keeps beyond the observed min/max,
# as a fraction of the observed span. Prevents single-candidate populations
# from getting a degenerate zero-width range.
_RANGE_MARGIN_FRAC = 0.1


class MapElitesEvolutionAlgorithm(EvolutionAlgorithm):
    """Quality-diversity EA: maintain an archive of per-niche elites."""

    def __init__(
        self,
        candidate_store: CandidateStore,
        features: list[FeatureSpec] | None = None,
        max_candidate_num: int = 12,
        elite_per_cell: int = 2,
        exploration_ratio: float = 0.2,
        exploitation_ratio: float = 0.6,
        constraints: dict[str, tuple[str, float]] | None = None,
        pareto_filter_elites: bool = True,
        zero_is_broken: tuple[str, ...] = (),
        seed: int | None = None,
    ):
        """
        Args:
            candidate_store: Shared population store.
            features: Behavior-descriptor dimensions (where a candidate lands).
                Fitness for within-cell ranking is always ``avg_score``.
                Defaults to eval.accuracy x system.latency (3 x 3).
            max_candidate_num: Maximum live population (= archive capacity).
            elite_per_cell: How many top candidates to keep per cell
                (default 2). Values > 1 give the selection operator
                sub-optimal-but-different mutation starting points inside a
                niche, which is the archive-native way to keep lineage
                diversity. Capacity permitting, a cell keeps this many elites
                even when they are dominated by another cell's elite.
            exploration_ratio: Probability of cell-uniform elite sampling.
            exploitation_ratio: Probability of uniform sampling over all
                archive elites. The remainder goes to the illumination mode
                (under-visited cells).
            constraints: Optional hard limits, e.g.
                ``{"system.tokens": ("<=", 50_000), "system.latency": ("<=", 60.0)}``.
            pareto_filter_elites: When True (default), keep only cell elites
                that are not Pareto-dominated by another elite on
                ``score + configured descriptors``. This drops useless corners
                such as "high latency + low score" that MAP-Elites would
                otherwise keep. Set False for pure per-cell elitism.
            seed: Optional RNG seed for deterministic selection in tests.
            zero_is_broken: Feature metrics whose exact zero marks a broken
                measurement (a rollout that never produced anything) rather
                than real performance; such candidates never enter Pareto
                filtering, binning or selection. Empty by default, so every
                measured candidate competes; name the metrics your task
                reports when zero cannot be a real result for them.
        """
        super().__init__(candidate_store)
        self._feature_specs = list(features) if features else default_feature_specs()
        # Every spec joins the Pareto comparison vector; only grid=True
        # specs also bin the archive cell coordinates.
        self._grid_specs = [s for s in self._feature_specs if s.grid]
        # Public, JSON-serializable mirrors for parameters.jsonl (binned
        # dimensions only — grid=False specs are not cell axes).
        self.feature_dimensions = [spec.name for spec in self._grid_specs]
        self.feature_bins = [spec.bins for spec in self._grid_specs]

        self.max_candidate_num = max(1, max_candidate_num)
        self.elite_per_cell = max(1, elite_per_cell)
        self.exploration_ratio = exploration_ratio
        self.exploitation_ratio = exploitation_ratio
        self.constraints = dict(constraints or {})
        self.pareto_filter_elites = pareto_filter_elites
        self.zero_is_broken = tuple(zero_is_broken)
        self._rng = random.Random(seed)
        # Adaptive feature bounds: expand on new extremes, shrink toward the
        # live population on every call (see module docstring).
        self._range_cache: dict[str, tuple[float, float]] = {}
        self._cell_visits: dict[str, int] = {}

    # ── selection ────────────────────────────────────────────────────

    def select(self, num: int = 1) -> list[str]:
        """Pick up to ``num`` distinct archive elites to mutate next.

        Only ``pending`` archive elites are eligible — the population IS the
        archive, so there are no non-elite candidates to fall back on. When
        every elite is ``evolving`` (or none exists yet), returns ``[]`` and
        the slot simply waits; idling is the price of archive purity.

        Sampling modes:
          - explore:     uniform over occupied cells, then uniform within one
          - exploit:     uniform over all archive elites
          - illuminate:  weighted toward elites of under-visited cells
        """
        store = self.candidate_store

        pending = store.get_pool_by_state("pending")
        if not pending:
            return []

        evolving: list[CandidateMeta] | None = None
        if self.constraints:
            evolving = store.get_pool_by_state("evolving")
            # Partition out infeasible candidates across BOTH pending and
            # evolving whenever at least one feasible candidate exists, so an
            # over-budget evolving candidate cannot dominate feasible pending
            # elites. When every alive candidate violates constraints (e.g. an
            # over-budget root), keep the full pool so evolution does not
            # deadlock at iteration 0.
            feasible_pending: list[CandidateMeta] = []
            skipped_pending: list[CandidateMeta] = []
            for meta in pending:
                (feasible_pending if self._is_feasible(meta) else skipped_pending).append(meta)
            feasible_evolving = [m for m in evolving if self._is_feasible(m)]
            if feasible_pending or feasible_evolving:
                if not feasible_pending:
                    logger.info("MAP-Elites select: all pending candidates violate constraints")
                    return []
                for meta in skipped_pending:
                    logger.info("MAP-Elites skips %s: violates constraints", meta.candidate_id)
                pending = feasible_pending
                evolving = feasible_evolving
            else:
                logger.info(
                    "MAP-Elites select: all alive candidates violate constraints; "
                    "falling back to full pool"
                )

        _values, summaries = self._compute_values(pending)
        scored_ids = [m.candidate_id for m in pending if summaries[m.candidate_id].score_list]

        if not scored_ids:
            # No candidate has validation scores yet — the very first slot of
            # a fresh run has no archive to sample; fall back to uniform.
            k = min(num, len(pending))
            return self._rng.sample([m.candidate_id for m in pending], k)

        # Archive membership is computed over pending + evolving: an evolving
        # elite is still an archive member (just not selectable), so a pending
        # candidate in its cell is NOT promoted to elite by its absence.
        all_metas = pending + (
            evolving if evolving is not None else store.get_pool_by_state("evolving")
        )
        all_values, all_summaries = self._compute_values(all_metas)
        # Quality gate BEFORE Pareto (same rule as eliminate()): a zero cost
        # or zero accuracy measurement is broken, not real — never selectable.
        candidates_pool = {
            cid for cid, row in all_values.items()
            if not self._fails_quality_gate(row)
        }
        # Pareto BEFORE binning: a dominated candidate can never become an
        # elite, and letting one into range resolution would let a single
        # outlier stretch the adaptive bins and collapse everyone else into
        # one cell.
        if self.pareto_filter_elites:
            survivors = self._filter_dominated_elites(candidates_pool, all_values, all_summaries)
        else:
            survivors = candidates_pool
        binned_values = {cid: v for cid, v in all_values.items() if cid in survivors}
        ranges = self._resolve_ranges(binned_values)
        cells = self._cells(binned_values, ranges)
        archive = self._archive(cells, all_summaries)
        elite_ids = {cid for ids in archive.values() for cid in ids}

        # Archive-only semantics: only elites are selectable.
        eligible = [m.candidate_id for m in pending if m.candidate_id in elite_ids]
        if not eligible:
            logger.info(
                "MAP-Elites select: no pending archive elite (elites busy or empty); "
                "slot waits"
            )
            return []

        cell_of = {cid: cells[cid] for cid in eligible if cid in cells}
        remaining = set(eligible)
        selected: list[str] = []

        for _ in range(min(num, len(remaining))):
            if not remaining:
                break
            roll = self._rng.random()
            mode: str
            if roll < self.exploration_ratio:
                # Cell-uniform: every occupied niche gets the same chance,
                # then a random elite within that cell.
                by_cell: dict[str, list[str]] = {}
                for cid in remaining:
                    by_cell.setdefault(cell_of.get(cid, _UNBINNED), []).append(cid)
                cell_key = self._rng.choice(sorted(by_cell))
                pool = by_cell[cell_key]
                weights = None
                mode = "explore"
            elif roll < self.exploration_ratio + self.exploitation_ratio:
                # Uniform over elites: every elite gets the same chance to
                # improve, regardless of its niche (OpenEvolve-style).
                pool = list(remaining)
                weights = None
                mode = "exploit"
            else:
                # Illumination: prefer elites sitting in under-visited cells.
                pool = list(remaining)
                weights = [
                    1.0 / (1.0 + self._cell_visits.get(cell_of.get(cid, _UNBINNED), 0))
                    for cid in pool
                ]
                mode = "illuminate"

            cid = self._rng.choices(pool, weights=weights, k=1)[0]
            selected.append(cid)
            remaining.discard(cid)
            cell_key = cell_of.get(cid, _UNBINNED)
            self._cell_visits[cell_key] = self._cell_visits.get(cell_key, 0) + 1
            logger.info(
                "MAP-Elites selected=%s mode=%s cell=%s avg_score=%.4f "
                "(pending=%d, eligible_elites=%d, filled_cells=%d)",
                cid,
                mode,
                cell_key,
                summaries[cid].avg_score,
                len(pending),
                len(eligible),
                len(archive),
            )

        return selected

    # ── elimination ──────────────────────────────────────────────────

    def eliminate(self) -> list[tuple[str, str]]:
        """Retire every pending candidate outside the bounded elite archive.

        Keeps: each cell's top-``elite_per_cell`` elites (Pareto-filtered when
        enabled) and the global best, trimmed to ``max_candidate_num`` by
        evicting within-cell runners-up before cell champions so occupied
        niches stay covered. Everything else pending is retired — the
        population is the archive, so there is no non-elite pool.

        Never retires an ``evolving`` candidate (it finishes its slot first)
        and never retires the global best.
        """
        store = self.candidate_store
        metas = store.get_pool_by_state("pending", "evolving")
        if len(metas) <= 1:
            return []

        values, summaries = self._compute_values(metas)
        # Hard constraints BEFORE quality gate / Pareto / binning: whenever at
        # least one feasible candidate exists, infeasible candidates must not
        # Pareto-dominate feasible elites, displace cell members, stretch
        # adaptive ranges, or steal global-best protection. When every alive
        # candidate violates constraints (e.g. an over-budget root), fall back
        # to the full pool so evolution can recover into the feasible region.
        constraint_rejects = {
            cid for cid, summary in summaries.items()
            if self._violates_constraints(summary.metrics)
        }
        feasible_ids = set(values) - constraint_rejects
        active_ids = feasible_ids if feasible_ids else set(values)

        # Quality gate BEFORE Pareto: a measurement with zero cost or zero
        # accuracy is a broken measurement (nothing actually ran), never a
        # real result — retire it instead of letting it compete or haunt the
        # cost axis as an unbeatable phantom.
        quality_rejects = {
            cid for cid in active_ids
            if self._fails_quality_gate(values[cid])
        }
        # Pareto BEFORE binning, same reason as select(): dominated outliers
        # must not stretch the adaptive bins. Evolving members are never
        # retired below regardless of this classification.
        healthy_ids = active_ids - quality_rejects
        if self.pareto_filter_elites:
            survivor_ids = self._filter_dominated_elites(healthy_ids, values, summaries)
        else:
            survivor_ids = healthy_ids
        dominated_prebinning = healthy_ids - survivor_ids
        binned_values = {cid: v for cid, v in values.items() if cid in survivor_ids}
        ranges = self._resolve_ranges(binned_values)
        cells = self._cells(binned_values, ranges)
        archive = self._archive(cells, summaries)

        # Archive members are drawn from the undominated survivors above, so
        # no second Pareto pass is needed.
        keep = {cid for ids in archive.values() for cid in ids}
        meta_by_id = {m.candidate_id: m for m in metas}

        if constraint_rejects and feasible_ids:
            # Choose global-best protection from feasible candidates only so a
            # high-scoring over-budget candidate cannot steal best_id.
            best_pool = survivor_ids or feasible_ids
            best_id = max(
                best_pool,
                key=lambda cid: (
                    summaries[cid].avg_score,
                    meta_by_id[cid].generation,
                    meta_by_id[cid].created_at,
                ),
            )
        else:
            best = store.get_best_candidate()
            best_id = best[0].candidate_id if best is not None else None
        if best_id:
            keep.add(best_id)

        pending_ids = [m.candidate_id for m in metas if m.state == "pending"]
        evolving_ids = {m.candidate_id for m in metas if m.state == "evolving"}
        if not pending_ids:
            # Nothing selectable can be retired; evolving slots will be handled
            # on a later call after they flip back to pending.
            return []

        capacity_trimmed = self._trim_to_capacity(
            keep, archive, best_id, summaries, meta_by_id
        )

        # Never leave the live population empty (keep may hold only evolving
        # elites, which return to pending once their slots complete).
        if not (keep & set(pending_ids)) and not (keep & evolving_ids):
            fallback_pool = [cid for cid in pending_ids if cid in active_ids] or pending_ids
            fallback = max(fallback_pool, key=lambda c: summaries[c].avg_score)
            keep.add(fallback)

        eliminated: list[tuple[str, str]] = []
        for cid in pending_ids:
            if cid in keep or cid in evolving_ids:
                continue
            if not store.exists(cid):
                continue
            if cid in constraint_rejects and cid not in active_ids:
                reason = "violates cost constraint"
            elif cid in quality_rejects:
                reason = "quality gate (zero measurement)"
            elif cid in dominated_prebinning:
                reason = "dominated (pre-binning Pareto)"
            elif cid in capacity_trimmed:
                reason = (
                    f"capacity trim (max_candidate_num={self.max_candidate_num}, "
                    f"avg_score={summaries[cid].avg_score:.4f})"
                )
            elif cid in cells:
                cell = cells[cid]
                elite = archive.get(cell, [None])[0]
                reason = f"non-elite in cell {cell} (elite={elite})"
            else:
                reason = "unbinned (missing feature values)"
            logger.info("MAP-Elites eliminate %s (%s)", cid, reason)
            store.retire(cid)
            eliminated.append((cid, reason))

        return eliminated

    # ── acceptance ───────────────────────────────────────────────────

    def accept_candidate(self, ctx: CandidateAcceptanceContext) -> CandidateDecision:
        """Hard-constraint gate only.

        MAP-Elites does not widen the score gate: a child that does not beat its
        parent is left to the optimizer's normal rule (reflection or retire).
        The one override is a hard budget — if the child breaks a constraint the
        parent respected, reject it before paying for a val run.

        Quality-diversity comes from the archive (niche retention), not from
        accepting score-losing children.
        """
        child_violates = self._violates_constraints(ctx.child_metrics)
        parent_violates = self._violates_constraints(ctx.parent_metrics)

        # A child that breaks a budget the parent respected is not worth a val run.
        # When both already violate, let the default rule decide.
        if child_violates and not parent_violates:
            logger.info(
                "MAP-Elites rejects %s: child violates constraints (%s)",
                ctx.child_id,
                ctx.child_metrics,
            )
            return CandidateDecision.REJECT

        return CandidateDecision.DEFAULT

    def is_reflection_result_acceptable(
        self,
        root_metrics: dict[str, float],
        child_metrics: dict[str, float],
    ) -> bool:
        """Hard-constraint gate for reflection winners, mirroring accept_candidate.

        Reflection descendants bypass ``accept_candidate()``; without this gate
        an over-budget reflection winner would pay for a full val rollout and
        re-enter the population violating configured constraints. When the chain
        root already violates a constraint, allow reflection to proceed so the
        search can recover without deadlocking.
        """
        child_violates = self._violates_constraints(child_metrics)
        root_violates = self._violates_constraints(root_metrics)
        if child_violates and not root_violates:
            logger.info(
                "MAP-Elites vetoes reflection winner: child violates constraints (%s)",
                child_metrics,
            )
            return False
        return True

    # ── feature/grid helpers ─────────────────────────────────────────

    def _compute_values(
        self,
        metas: list[CandidateMeta],
    ) -> tuple[dict[str, dict[str, float]], dict[str, CandidateSummary]]:
        """Step 1/4 of the grid pipeline: raw descriptor values per candidate.

        Returns ``(values, summaries)`` where ``values[cid]`` maps each configured
        feature name to its raw value. A dimension whose extractor returns None
        is simply omitted, making the candidate "unbinned" downstream.

        Also caches the values on ``CandidateMeta.features`` so the visualizer
        and later calls can inspect them without re-reading the artifact tree.
        """
        summaries: dict[str, CandidateSummary] = {}
        pairs: list[tuple[CandidateMeta, CandidateSummary]] = []
        for meta in metas:
            summary = self.candidate_store.get_summary(meta.candidate_id)
            if summary is None:
                summary = CandidateSummary(candidate_id=meta.candidate_id)
            summaries[meta.candidate_id] = summary
            pairs.append((meta, summary))

        values: dict[str, dict[str, float]] = {}
        for meta, summary in pairs:
            ctx = CandidateContext(
                meta=meta,
                summary=summary,
                artifact_dir=meta.artifact_dir,
                all_candidates=pairs,
            )
            row: dict[str, float] = {}
            for spec in self._feature_specs:
                value = feature_value(spec, ctx)
                if value is not None:
                    row[spec.name] = value
            values[meta.candidate_id] = row
            if meta.features != row:
                meta.features = dict(row)
                self.candidate_store.save_meta(meta.candidate_id, meta)
        return values, summaries

    def _shrink_ranges_toward(
        self,
        spec: FeatureSpec,
        observed: list[float],
    ) -> None:
        """Converge the cached bounds toward the live population.

        Shrinks the cached ``[low, high]`` to the observed min/max plus a
        10% margin, but never beyond what is already cached (expansion is
        handled by ``resolve_range`` afterwards). Fixed ``value_range``
        dimensions are left alone. Without this, a dead outlier (e.g. a
        381s candidate) pins the bounds forever and the grid collapses into
        a single occupied cell once the population moves on.
        """
        if spec.value_range is not None or not observed:
            return
        lo, hi = min(observed), max(observed)
        if hi <= lo:
            return
        # Bounds = observed range plus a 10% headroom on both sides. A new
        # extreme arriving next call expands via ``resolve_range`` as before;
        # the point is that dead outliers no longer pin the far side.
        margin = (hi - lo) * _RANGE_MARGIN_FRAC
        new_lo, new_hi = lo - margin, hi + margin
        if new_hi > new_lo:
            self._range_cache[spec.name] = (new_lo, new_hi)

    def _resolve_ranges(
        self,
        values: dict[str, dict[str, float]],
    ) -> dict[str, tuple[float, float]]:
        """Step 2/4: low/high bound for each dimension.

        Fixed ``FeatureSpec.value_range`` wins. Otherwise the bound tracks the
        live population: first shrunk toward the observed min/max (plus a
        margin), then expanded if a new extreme arrived — so bounds follow
        the population as it evolves instead of fossilizing early outliers.
        """
        ranges: dict[str, tuple[float, float]] = {}
        for spec in self._grid_specs:
            observed = [row[spec.name] for row in values.values() if spec.name in row]
            # Converge the cached bounds toward the observed population first,
            # then expand for new extremes. The bounds used for THIS call's cell
            # assignment must already reflect every candidate being judged —
            # including an arriving candidate that is itself the new extreme —
            # otherwise the first carrier of a new extreme is binned against the
            # previous call's stale bounds and may be eliminated from the very
            # niche it introduces.
            self._shrink_ranges_toward(spec, observed)
            ranges[spec.name] = resolve_range(spec, observed, self._range_cache)
        return ranges

    def _cells(
        self,
        values: dict[str, dict[str, float]],
        ranges: dict[str, tuple[float, float]],
    ) -> dict[str, str]:
        """Step 3/4: raw descriptor values -> a stable cell key like ``"2-1"``.

        Candidates missing any configured dimension are omitted (unbinned):
        they cannot be compared inside a niche and may not enter the archive.
        """
        cells: dict[str, str] = {}
        for cid, row in values.items():
            if any(spec.name not in row for spec in self._grid_specs):
                continue
            coords = [
                compute_bin(spec, row[spec.name], *ranges[spec.name])
                for spec in self._grid_specs
            ]
            cells[cid] = "-".join(str(coord) for coord in coords)
        return cells

    def _archive(
        self,
        cells: dict[str, str],
        summaries: dict[str, CandidateSummary],
    ) -> dict[str, list[str]]:
        """Step 4/4: cell key -> its top-k elite candidate ids.

        Ranking inside a cell is by ``(avg_score, generation, created_at)``
        descending; ``avg_score`` is fitness, the other two are deterministic
        tiebreaks. This is the archive that both ``select`` and ``eliminate``
        consult — the population itself lives in the CandidateStore.
        """
        groups: dict[str, list[str]] = {}
        for cid, cell in cells.items():
            groups.setdefault(cell, []).append(cid)

        archive: dict[str, list[str]] = {}
        for cell, cids in groups.items():
            metas = {cid: self.candidate_store.get_meta(cid) for cid in cids}

            def sort_key(
                cid: str, metas: dict[str, CandidateMeta | None] = metas
            ) -> tuple[float, int, datetime]:
                meta = metas[cid]
                return (
                    summaries[cid].avg_score,
                    meta.generation if meta else 0,
                    meta.created_at if meta else datetime.min,
                )

            ordered = sorted(cids, key=sort_key, reverse=True)
            archive[cell] = ordered[: self.elite_per_cell]
        return archive

    def _trim_to_capacity(
        self,
        keep: set[str],
        archive: dict[str, list[str]],
        best_id: str | None,
        summaries: dict[str, CandidateSummary],
        meta_by_id: dict[str, CandidateMeta],
    ) -> set[str]:
        """Trim ``keep`` in place down to ``max_candidate_num``.

        Two-tier eviction preserves niche coverage before shrinking occupied
        cells:
          1. Within-cell runners-up (rank >= 1 when ``elite_per_cell > 1``),
             lowest ``(avg_score, generation, created_at)`` first.
          2. Cell champions (rank 0), lowest ``(avg_score, generation,
             created_at)`` first, once every cell has a single representative.

        ``best_id`` is never evicted. Returns the set of trimmed candidate ids.
        """
        if len(keep) <= self.max_candidate_num:
            return set()

        cell_rank: dict[str, int] = {
            cid: rank
            for ids in archive.values()
            for rank, cid in enumerate(ids)
        }

        def eviction_key(cid: str) -> tuple[int, float, int, datetime, int, str]:
            rank = cell_rank.get(cid)
            tier = -1 if rank is None else (1 if rank == 0 else 0)
            meta = meta_by_id.get(cid)
            return (
                tier,
                summaries[cid].avg_score,
                meta.generation if meta else 0,
                meta.created_at if meta else datetime.min,
                -(rank or 0),
                cid,
            )

        removable = sorted(
            (cid for cid in keep if cid != best_id),
            key=eviction_key,
        )
        trimmed: set[str] = set()
        for cid in removable:
            if len(keep) <= self.max_candidate_num:
                break
            keep.discard(cid)
            trimmed.add(cid)
        return trimmed

    @staticmethod
    def _is_maximize_metric(name: str) -> bool:
        """Fallback direction heuristic; FeatureSpec.higher_is_better overrides it."""
        if name in ("system.tokens", "system.total_tokens", "system.latency", "complexity"):
            return False
        return not name.startswith("artifact.")

    def _elite_vector(
        self,
        candidate_id: str,
        values: dict[str, dict[str, float]],
        summaries: dict[str, CandidateSummary],
    ) -> list[tuple[float, bool]] | None:
        """Comparison vector for Pareto filtering: ``(value, higher_is_better)``.

        Always includes ``avg_score`` (fitness), then every configured descriptor
        except ``score``. Returns None when a descriptor value is missing — such
        an elite is kept rather than declared dominated.
        """
        vector: list[tuple[float, bool]] = [
            (float(summaries[candidate_id].avg_score), True)
        ]
        row = values.get(candidate_id, {})
        for spec in self._feature_specs:
            if spec.name == "score":
                continue
            if spec.name not in row:
                return None
            maximize = (
                spec.higher_is_better
                if spec.higher_is_better is not None
                else self._is_maximize_metric(spec.name)
            )
            vector.append((float(row[spec.name]), maximize))
        return vector

    @staticmethod
    def _dominates(
        vector_a: list[tuple[float, bool]] | None,
        vector_b: list[tuple[float, bool]] | None,
    ) -> bool:
        """Pareto dominance (A >= B on all dimensions, strictly better on one)."""
        if vector_a is None or vector_b is None or len(vector_a) != len(vector_b):
            return False
        at_least_as_good = True
        strictly_better = False
        for (value_a, maximize), (value_b, _) in zip(vector_a, vector_b, strict=True):
            if maximize:
                if value_a + SCORE_EPS < value_b:
                    at_least_as_good = False
                    break
                if value_a > value_b + SCORE_EPS:
                    strictly_better = True
            else:
                if value_a - SCORE_EPS > value_b:
                    at_least_as_good = False
                    break
                if value_a < value_b - SCORE_EPS:
                    strictly_better = True
        return at_least_as_good and strictly_better

    def _filter_dominated_elites(
        self,
        elite_ids: set[str],
        values: dict[str, dict[str, float]],
        summaries: dict[str, CandidateSummary],
    ) -> set[str]:
        """Drop members that another member Pareto-dominates.

        Applied before binning (call sites pass the full id set, not just
        cell elites) so dominated outliers never reach range resolution.
        Removes useless corners (e.g. high latency + low score) that pure
        per-cell elitism would keep. Missing-descriptor members are kept.
        """
        if len(elite_ids) <= 1:
            return set(elite_ids)
        vectors = {
            cid: self._elite_vector(cid, values, summaries) for cid in elite_ids
        }
        kept: set[str] = set()
        for cid in elite_ids:
            vector = vectors[cid]
            if vector is None:
                kept.add(cid)
                continue
            if any(
                self._dominates(vectors[other], vector)
                for other in elite_ids
                if other != cid
            ):
                continue
            kept.add(cid)
        return kept or set(elite_ids)

    def _fails_quality_gate(self, row: dict[str, float]) -> bool:
        """True when a metric in ``zero_is_broken`` measures exactly zero.

        ``row`` holds only the configured feature dimensions, so the gate
        applies to the listed metrics among them.
        """
        return any(row.get(name) == 0.0 for name in self.zero_is_broken)

    def _is_feasible(self, meta: CandidateMeta) -> bool:
        """True when a candidate's validated metrics satisfy all hard constraints."""
        summary = self.candidate_store.get_summary(meta.candidate_id)
        return summary is None or not self._violates_constraints(summary.metrics)

    def _violates_constraints(self, metrics: dict[str, float]) -> bool:
        """Does this metric map break any configured hard budget?

        ``constraints`` is e.g. ``{"system.tokens": ("<=", 50_000)}``. Missing
        keys pass — absence of a measurement is not a violation.
        """
        for key, rule in self.constraints.items():
            if key not in metrics:
                continue
            try:
                op, limit = rule
                limit = float(limit)
            except (TypeError, ValueError):
                logger.warning("Invalid constraint for %s: %r", key, rule)
                continue
            value = metrics[key]
            if op == "<=" and not value <= limit:
                return True
            if op == "<" and not value < limit:
                return True
            if op == ">=" and not value >= limit:
                return True
            if op == ">" and not value > limit:
                return True
            if op == "==" and value != limit:
                return True
        return False
