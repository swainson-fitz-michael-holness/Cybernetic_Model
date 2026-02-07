#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CYBERNETIC COLLATZ INTELLIGENCE (ODD-ONLY)

We explore the inverse graph of the odd-only Collatz map:
  U(n) = (3n+1) / 2^{v2(3n+1)} for odd n.

Inverse odd predecessor generator:
  n = (2^a * m - 1) / 3
for admissible exponents a based on m mod 3 parity constraints.

This implementation is a cybernetic architecture with four loops:
  1) Sensing      : coverage lenses, entropy dynamics, frontier pressure.
  2) Planning     : short-horizon model-predictive rollout on inverse actions.
  3) Control      : adaptive gains (homeostatic controller over exploration/cost).
  4) Learning     : online value model + UCB bandit + transition surprisal model.

It is still not a proof engine. It is an adaptive structure explorer that emits
certificates, tracks novelty/compressibility, and self-tunes decisions.
"""

from __future__ import annotations

import argparse
import dataclasses as dc
import heapq
import json
import math
import os
import random
import time
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple


# -----------------------------
# Math utilities
# -----------------------------

def clamp(x: float, lo: float, hi: float) -> float:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def v2(x: int) -> int:
    """2-adic valuation v2(x): largest k such that 2^k divides x. Assumes x>0."""
    return (x & -x).bit_length() - 1


def odd_only_forward_U(n: int) -> int:
    """Compute U(n) for odd n: (3n+1)/2^{v2(3n+1)} -> odd."""
    assert n > 0 and (n & 1) == 1
    t = 3 * n + 1
    a = v2(t)
    return t >> a


def odd_only_forward_exponents(n: int, max_steps: int = 100000) -> Tuple[List[int], bool]:
    """
    Deterministic forward odd-only trajectory.
    Returns (a_seq, reached_one) where a_seq records v2(3n+1) at each step.
    """
    if n <= 0 or (n & 1) == 0:
        raise ValueError("Target must be a positive odd integer.")
    seq: List[int] = []
    seen: Set[int] = set()
    cur = n
    for _ in range(max_steps):
        if cur == 1:
            return seq, True
        if cur in seen:
            return seq, False
        seen.add(cur)
        t = 3 * cur + 1
        a = v2(t)
        seq.append(a)
        cur = t >> a
    return seq, False


def admissible_exponents(m: int, max_a: int) -> List[int]:
    """
    Return admissible a in [1..max_a] such that 2^a*m ≡ 1 (mod 3),
    using parity rule based on m mod 3.
    """
    r = m % 3
    if r == 0:
        return []
    if r == 1:
        return list(range(2, max_a + 1, 2))
    return list(range(1, max_a + 1, 2))


def pre_odd(m: int, a: int) -> Optional[int]:
    """
    Candidate odd predecessor: n=(2^a*m - 1)/3.
    Returns n if it is a positive odd integer, else None.
    """
    num = (m << a) - 1
    if num % 3 != 0:
        return None
    n = num // 3
    if n <= 0 or (n & 1) == 0:
        return None
    return n


def inverse_path_from_base(a_seq_forward: List[int]) -> List[int]:
    """
    Build inverse path from base (1) using the forward exponent sequence.
    Returns odd path from 1 to target (inclusive).
    """
    path = [1]
    cur = 1
    for a in reversed(a_seq_forward):
        nxt = pre_odd(cur, a)
        if nxt is None:
            raise ValueError(f"Invalid inverse step for a={a} from m={cur}.")
        path.append(nxt)
        cur = nxt
    return path


# -----------------------------
# Entropy and novelty lenses
# -----------------------------

@dc.dataclass
class EntropyTracker:
    """
    Track entropy of a discrete distribution over tokens with counts c_i.

    Maintain:
      N = total count
      S = sum_i c_i * ln(c_i)

    Entropy (bits):
      H = [ln(N) - S/N] / ln(2)
    """

    counts: Dict[Tuple[int, ...], int] = dc.field(default_factory=dict)
    N: int = 0
    S: float = 0.0

    def entropy_bits(self) -> float:
        if self.N <= 1:
            return 0.0
        return (math.log(self.N) - self.S / self.N) / math.log(2)

    def peek_drop(self, token: Tuple[int, ...]) -> float:
        """Return H_before - H_after if token is added, without mutation."""
        H_before = self.entropy_bits()
        c = self.counts.get(token, 0)
        S2 = self.S
        if c > 0:
            S2 -= c * math.log(c)
        c2 = c + 1
        S2 += c2 * math.log(c2)
        N2 = self.N + 1
        if N2 <= 1:
            H_after = 0.0
        else:
            H_after = (math.log(N2) - S2 / N2) / math.log(2)
        return H_before - H_after

    def add(self, token: Tuple[int, ...]) -> float:
        """Add token and return entropy drop H_before - H_after (bits)."""
        H_before = self.entropy_bits()
        c = self.counts.get(token, 0)
        if c > 0:
            self.S -= c * math.log(c)
        c2 = c + 1
        self.counts[token] = c2
        self.S += c2 * math.log(c2)
        self.N += 1
        H_after = self.entropy_bits()
        return H_before - H_after


@dc.dataclass
class CoverageLenses:
    """
    Coverage over moduli M=2^p*3^q with information-weighted novelty.

    Weighted gain biases toward lenses with high modulus and sparse occupancy.
    """

    moduli: List[int]
    coverage: Dict[int, Set[int]] = dc.field(init=False)

    def __post_init__(self):
        self.coverage = {M: set() for M in self.moduli}

    def delta_count(self, n: int) -> int:
        inc = 0
        for M in self.moduli:
            if (n % M) not in self.coverage[M]:
                inc += 1
        return inc

    def delta_weighted(self, n: int) -> float:
        gain = 0.0
        for M in self.moduli:
            r = n % M
            if r in self.coverage[M]:
                continue
            occupancy = len(self.coverage[M])
            gain += 1.0 + math.log2(M + 1.0) / (1.0 + math.sqrt(occupancy + 1.0))
        return gain

    def apply(self, n: int) -> None:
        for M in self.moduli:
            self.coverage[M].add(n % M)

    def summary(self) -> List[Tuple[int, int]]:
        return [(M, len(self.coverage[M])) for M in sorted(self.moduli)]


# -----------------------------
# Learning components
# -----------------------------

@dc.dataclass
class TransitionSurprisalModel:
    """
    Bayesian transition model p(a | state_key(m, depth)).

    Surprisal is -log2 p(a|state), used as an exploration signal.
    """

    alpha: float = 0.5
    counts: Dict[Tuple[int, int, int], Dict[int, int]] = dc.field(default_factory=dict)
    totals: Dict[Tuple[int, int, int], int] = dc.field(default_factory=dict)

    def state_key(self, m: int, depth: int) -> Tuple[int, int, int]:
        return (m % 3, m % 8, depth & 7)

    def surprisal_bits(self, key: Tuple[int, int, int], a: int, max_a: int) -> float:
        bucket = self.counts.get(key)
        total = self.totals.get(key, 0)
        support = max(1, max_a)
        c = 0 if bucket is None else bucket.get(a, 0)
        p = (c + self.alpha) / (total + self.alpha * support)
        return -math.log2(p)

    def update(self, key: Tuple[int, int, int], a: int) -> None:
        bucket = self.counts.get(key)
        if bucket is None:
            bucket = {}
            self.counts[key] = bucket
        bucket[a] = bucket.get(a, 0) + 1
        self.totals[key] = self.totals.get(key, 0) + 1


@dc.dataclass
class UCBActionBandit:
    """UCB1 bandit over coarse action keys."""

    c: float = 0.8
    pulls: Dict[Tuple[int, int, int, int], int] = dc.field(default_factory=dict)
    means: Dict[Tuple[int, int, int, int], float] = dc.field(default_factory=dict)
    total_pulls: int = 0

    def bonus(self, key: Tuple[int, int, int, int]) -> float:
        n = self.pulls.get(key, 0)
        if n == 0:
            return 1.0 + self.c
        return self.c * math.sqrt(math.log(self.total_pulls + 2.0) / n)

    def ucb(self, key: Tuple[int, int, int, int]) -> float:
        return self.means.get(key, 0.0) + self.bonus(key)

    def update(self, key: Tuple[int, int, int, int], reward: float) -> None:
        n = self.pulls.get(key, 0) + 1
        prev = self.means.get(key, 0.0)
        self.means[key] = prev + (reward - prev) / n
        self.pulls[key] = n
        self.total_pulls += 1


@dc.dataclass
class OnlineLinearValue:
    """Tiny online linear model V(x)=w·x+b for long-horizon utility."""

    dim: int
    lr: float
    l2: float = 1e-4
    weights: List[float] = dc.field(init=False)
    bias: float = 0.0

    def __post_init__(self):
        self.weights = [0.0 for _ in range(self.dim)]

    def predict(self, x: Tuple[float, ...]) -> float:
        s = self.bias
        for wi, xi in zip(self.weights, x):
            s += wi * xi
        return s

    def update(self, x: Tuple[float, ...], target: float) -> float:
        pred = self.predict(x)
        err = target - pred
        self.bias += self.lr * err
        for i, xi in enumerate(x):
            grad = err * xi - self.l2 * self.weights[i]
            self.weights[i] += self.lr * grad
        return err

    def weight_norm(self) -> float:
        return math.sqrt(sum(w * w for w in self.weights))


# -----------------------------
# Cybernetic controller
# -----------------------------

@dc.dataclass
class CyberneticController:
    cfg: "CyberConfig"
    coverage_gain: float = 1.0
    entropy_gain: float = 1.0
    exploration_gain: float = 1.0
    cost_gain: float = 1.0
    _frontier_i: float = 0.0
    _entropy_i: float = 0.0
    _last_entropy: Optional[float] = None

    def adapt(self, frontier_size: int, entropy_bits: float, no_progress_streak: int) -> None:
        target_frontier = max(1, self.cfg.target_frontier)
        frontier_error = (target_frontier - frontier_size) / float(target_frontier)
        self._frontier_i = clamp(self._frontier_i + frontier_error, -8.0, 8.0)

        if self._last_entropy is None:
            entropy_rate = 0.0
        else:
            entropy_rate = entropy_bits - self._last_entropy
        entropy_error = self.cfg.target_entropy_rate - entropy_rate
        self._entropy_i = clamp(self._entropy_i + entropy_error, -8.0, 8.0)
        self._last_entropy = entropy_bits

        adapt = self.cfg.adaptation_rate
        streak_scale = 1.0
        if self.cfg.no_progress_k is not None and self.cfg.no_progress_k > 0:
            streak_scale = 1.0 + min(1.5, no_progress_streak / float(self.cfg.no_progress_k))

        self.exploration_gain = clamp(
            1.0 + adapt * streak_scale * (1.25 * frontier_error + 0.20 * self._frontier_i),
            0.25,
            4.0,
        )
        self.cost_gain = clamp(
            1.0 - adapt * (0.90 * frontier_error),
            0.20,
            3.0,
        )
        self.entropy_gain = clamp(
            1.0 + adapt * (1.20 * entropy_error + 0.20 * self._entropy_i),
            0.20,
            4.0,
        )
        self.coverage_gain = clamp(
            1.0 + adapt * (0.80 * entropy_error + 0.15 * self._entropy_i),
            0.20,
            4.0,
        )

    def immediate_score(
        self,
        cov_inc: int,
        cov_weighted: float,
        ent_drop: float,
        branch_est: int,
        surprisal_bits: float,
        a: int,
        bitlen: int,
    ) -> float:
        return (
            self.cfg.lambda_cov * self.coverage_gain * (0.35 * float(cov_inc) + cov_weighted)
            + self.cfg.lambda_ent * self.entropy_gain * ent_drop
            + 0.08 * self.exploration_gain * float(branch_est)
            + 0.05 * self.exploration_gain * surprisal_bits
            - self.cfg.lambda_a * float(a)
            - self.cfg.lambda_cost * self.cost_gain * float(bitlen)
        )


# -----------------------------
# Explorer state and logic
# -----------------------------

@dc.dataclass
class NodeInfo:
    parent: Optional[int]
    a: Optional[int]
    depth: int
    created_step: int
    utility: float = 0.0


@dc.dataclass
class Candidate:
    parent: int
    a: int
    n: int
    depth: int
    signature: Tuple[int, ...]
    transition_key: Tuple[int, int, int]
    action_key: Tuple[int, int, int, int]
    cov_inc: int
    cov_weighted: float
    ent_drop_est: float
    branch_est: int
    surprisal_bits: float
    base_score: float
    value_pred: float
    bandit_ucb: float
    value_features: Tuple[float, ...]
    plan_score: float = 0.0
    total_score: float = 0.0


@dc.dataclass
class AcceptRecord:
    cov_inc: int
    cov_weighted: float
    ent_drop: float
    branch_est: int


@dc.dataclass
class CyberConfig:
    steps: int = 20000
    max_nodes: int = 200000
    max_a: int = 40

    # Lenses for coverage: moduli 2^p * 3^q
    p_max: int = 6
    q_max: int = 4

    # Controller sampling
    frontier_samples: int = 24
    top_a_per_m: int = 10

    # Base objective weights
    lambda_cov: float = 1.0
    lambda_ent: float = 0.25
    lambda_a: float = 0.01
    lambda_cost: float = 0.02

    # Frontier scoring
    frontier_novelty_boost: float = 1.0
    frontier_size_penalty: float = 0.0

    # Output
    report_every: int = 500
    seed: int = 1
    out_jsonl: Optional[str] = None
    random_seed: int = 7

    # Limits
    max_depth: Optional[int] = None
    max_bitlen: Optional[int] = 49

    # Acceptance policy
    accept_top_k: int = 1
    accept_score_min: Optional[float] = None
    diversity_penalty: float = 0.12

    # Stop rule
    no_progress_k: Optional[int] = 1000

    # Target build mode
    target: Optional[int] = None
    target_max_steps: int = 100000

    # Advanced cybernetic controls
    planning_horizon: int = 2
    planning_width: int = 3
    planning_candidates: int = 48
    planning_weight: float = 0.45
    gamma: float = 0.92

    bandit_c: float = 0.80
    value_lr: float = 0.04
    value_l2: float = 2e-4

    adaptation_rate: float = 0.08
    target_frontier: int = 128
    target_entropy_rate: float = 0.01


class CyberCollatzExplorer:
    def __init__(self, cfg: CyberConfig):
        self.cfg = cfg
        random.seed(cfg.random_seed)

        # Build moduli M=2^p*3^q
        self.moduli: List[int] = []
        for p in range(0, cfg.p_max + 1):
            pow2 = 1 << p
            pow3 = 1
            for _q in range(0, cfg.q_max + 1):
                self.moduli.append(pow2 * pow3)
                pow3 *= 3

        # Core trackers
        self.lenses = CoverageLenses(self.moduli)
        self.sig_tracker = EntropyTracker()
        self.transition_model = TransitionSurprisalModel()
        self.bandit = UCBActionBandit(c=cfg.bandit_c)
        self.value_model = OnlineLinearValue(dim=8, lr=cfg.value_lr, l2=cfg.value_l2)
        self.controller = CyberneticController(cfg)

        # Graph state
        self.visited: Set[int] = set()
        self.info: Dict[int, NodeInfo] = {}

        # Frontier min-heap storing (-priority, tiebreak, node)
        self.frontier: List[Tuple[float, int, int]] = []
        self._tiebreak = 0
        self.untried_a: Dict[int, List[int]] = {}

        # Stats
        self.accepted = 0
        self.rejected = 0
        self.best_bitlen = 0
        self.best_depth = 0
        self.reject_reasons = defaultdict(int)
        self.stop_reason: Optional[str] = None
        self.no_progress_streak = 0
        self._last_progress_sig: Optional[Tuple] = None

        self.total_realized_reward = 0.0
        self.value_updates = 0

        # Output
        self._out_fh = None
        if cfg.out_jsonl:
            os.makedirs(os.path.dirname(cfg.out_jsonl) or ".", exist_ok=True)
            self._out_fh = open(cfg.out_jsonl, "w", encoding="utf-8")

        # Seed node
        seed = cfg.seed
        if seed <= 0 or (seed & 1) == 0:
            raise ValueError("Seed must be a positive odd integer (use 1 for base cycle).")
        self._accept_node(seed, parent=None, a=None, depth=0, step=0, utility=0.0, is_seed=True)

    def close(self):
        if self._out_fh:
            self._out_fh.close()

    # ---------- Feature helpers ----------

    def signature(self, n: int) -> Tuple[int, ...]:
        return tuple(n % M for M in self.moduli)

    def delta_coverage(self, n: int) -> int:
        return self.lenses.delta_count(n)

    def update_coverage(self, n: int) -> None:
        self.lenses.apply(n)

    def cost(self, n: int) -> float:
        return float(n.bit_length())

    def priority_score(self, n: int) -> float:
        novelty = self.lenses.delta_weighted(n)
        branch = self._branching_estimate(n)
        size_pen = self.cfg.frontier_size_penalty * float(n.bit_length())
        return self.cfg.frontier_novelty_boost * novelty + 0.1 * float(branch) - size_pen

    def _progress_signature(self) -> Tuple:
        cov_vec = tuple(len(self.lenses.coverage[M]) for M in self.moduli)
        remaining_actions = sum(len(v) for v in self.untried_a.values())
        return (
            self.accepted,
            len(self.visited),
            len(self.sig_tracker.counts),
            len(self.frontier),
            remaining_actions,
            cov_vec,
        )

    def _pre_odd_with_reason(self, m: int, a: int) -> Tuple[Optional[int], Optional[str]]:
        num = (m << a) - 1
        if num % 3 != 0:
            return None, "rej_not_integer"
        n = num // 3
        if n <= 0:
            return None, "rej_not_integer"
        if (n & 1) == 0:
            return None, "rej_even_child"
        return n, None

    def _build_untried_a(self, m: int) -> List[int]:
        exps = admissible_exponents(m, self.cfg.max_a)
        if not exps:
            return []
        out: List[int] = []
        for a in exps:
            n, reason = self._pre_odd_with_reason(m, a)
            if n is None:
                if reason:
                    self.reject_reasons[reason] += 1
                continue
            if self.cfg.max_bitlen is not None and n.bit_length() > self.cfg.max_bitlen:
                self.reject_reasons["rej_bitlen"] += 1
                continue
            out.append(a)
        return out

    def _min_admissible_a(self, m: int) -> Optional[int]:
        r = m % 3
        if r == 0:
            return None
        return 2 if r == 1 else 1

    def _expandable_under_caps(self, m: int) -> bool:
        a0 = self._min_admissible_a(m)
        if a0 is None or a0 > self.cfg.max_a:
            return False
        n = pre_odd(m, a0)
        if n is None:
            return False
        if self.cfg.max_bitlen is not None and n.bit_length() > self.cfg.max_bitlen:
            return False
        return True

    def _branching_estimate(self, m: int) -> int:
        exps = admissible_exponents(m, self.cfg.max_a)
        if not exps:
            return 0
        if self.cfg.max_bitlen is None:
            return len(exps)
        count = 0
        for a in exps:
            n = pre_odd(m, a)
            if n is None:
                continue
            if n.bit_length() > self.cfg.max_bitlen:
                # n grows monotonically with a for fixed m, so we can stop.
                break
            count += 1
        return count

    def _peek_untried_as(self, m: int, k: int) -> List[int]:
        untried = self.untried_a.get(m)
        if not untried:
            return []
        if len(untried) <= k:
            return list(untried)
        small_n = max(1, k // 2)
        chosen = list(untried[:small_n])
        remaining = k - small_n
        if remaining > 0:
            chosen += random.sample(untried[small_n:], k=remaining)
        return chosen

    def _commit_tried_as(self, m: int, tried: List[int]) -> None:
        untried = self.untried_a.get(m)
        if not untried:
            return
        tried_set = set(tried)
        untried[:] = [a for a in untried if a not in tried_set]
        if not untried:
            self.untried_a.pop(m, None)

    def _action_key(self, m: int, a: int, depth: int, bitlen: int) -> Tuple[int, int, int, int]:
        return (m % 3, min(a, 12), min(depth // 2, 15), min(bitlen // 4, 31))

    def _value_features(
        self,
        depth: int,
        bitlen: int,
        cov_weighted: float,
        ent_drop_est: float,
        branch_est: int,
        surprisal_bits: float,
        a: int,
    ) -> Tuple[float, ...]:
        max_depth_norm = max(1.0, float(self.best_depth + 2))
        max_bitlen_norm = max(1.0, float(self.cfg.max_bitlen or bitlen))
        max_branch = max(1.0, float(self.cfg.max_a // 2))
        return (
            1.0,
            cov_weighted / max(1.0, float(len(self.moduli))),
            ent_drop_est,
            float(branch_est) / max_branch,
            surprisal_bits / 8.0,
            float(depth) / max_depth_norm,
            float(a) / max(1.0, float(self.cfg.max_a)),
            float(bitlen) / max_bitlen_norm,
        )

    # ---------- Core cybernetic loop ----------

    def run(self):
        t0 = time.time()
        last_step = 0
        self.stop_reason = "steps_exhausted"
        self._last_progress_sig = self._progress_signature()
        self.no_progress_streak = 0
        try:
            for step in range(1, self.cfg.steps + 1):
                last_step = step
                if len(self.visited) >= self.cfg.max_nodes:
                    self.stop_reason = "max_nodes"
                    break
                if not self.frontier:
                    self.stop_reason = "frontier_empty"
                    break

                self._cyber_step(step)

                cur_sig = self._progress_signature()
                if cur_sig == self._last_progress_sig:
                    self.no_progress_streak += 1
                else:
                    self.no_progress_streak = 0
                    self._last_progress_sig = cur_sig

                if self.cfg.no_progress_k is not None and self.no_progress_streak >= self.cfg.no_progress_k:
                    self.stop_reason = f"no_progress_{self.cfg.no_progress_k}"
                    break

                if self.cfg.report_every and (step % self.cfg.report_every == 0):
                    self._report(step, t0)
        finally:
            self._report(last_step if last_step > 0 else self.cfg.steps, t0, final=True)
            self.close()

    def _cyber_step(self, step: int):
        if not self.frontier:
            return

        # Homeostatic adaptation: keep search lively but bounded.
        self.controller.adapt(
            frontier_size=len(self.frontier),
            entropy_bits=self.sig_tracker.entropy_bits(),
            no_progress_streak=self.no_progress_streak,
        )

        sample: List[Tuple[float, int, int]] = []
        k = min(self.cfg.frontier_samples, len(self.frontier))
        for _ in range(k):
            sample.append(heapq.heappop(self.frontier))

        candidates: List[Candidate] = []
        reinserts: List[Tuple[float, int, int]] = []

        for prio, tb, m in sample:
            depth_m = self.info[m].depth

            if self.cfg.max_depth is not None and depth_m >= self.cfg.max_depth:
                self.reject_reasons["rej_depth"] += 1
                continue

            if m not in self.untried_a:
                continue

            chosen = self._peek_untried_as(m, self.cfg.top_a_per_m)
            tried_this_m: List[int] = []

            for a in chosen:
                tried_this_m.append(a)
                n = pre_odd(m, a)
                if n is None:
                    self.reject_reasons["rej_not_integer"] += 1
                    continue
                if n in self.visited:
                    self.reject_reasons["rej_duplicate_n"] += 1
                    continue
                if self.cfg.max_bitlen is not None and n.bit_length() > self.cfg.max_bitlen:
                    self.reject_reasons["rej_bitlen"] += 1
                    continue
                if self.cfg.max_depth is not None and (depth_m + 1) > self.cfg.max_depth:
                    self.reject_reasons["rej_depth"] += 1
                    continue
                if not self._expandable_under_caps(n):
                    self.reject_reasons["rej_leaf"] += 1
                    continue
                if odd_only_forward_U(n) != m:
                    self.reject_reasons["rej_not_integer"] += 1
                    continue

                cov_inc = self.delta_coverage(n)
                cov_weighted = self.lenses.delta_weighted(n)
                sig = self.signature(n)
                ent_drop_est = self.sig_tracker.peek_drop(sig)
                branch_est = self._branching_estimate(n)
                t_key = self.transition_model.state_key(m, depth_m)
                surprisal_bits = self.transition_model.surprisal_bits(t_key, a, self.cfg.max_a)

                base_score = self.controller.immediate_score(
                    cov_inc=cov_inc,
                    cov_weighted=cov_weighted,
                    ent_drop=ent_drop_est,
                    branch_est=branch_est,
                    surprisal_bits=surprisal_bits,
                    a=a,
                    bitlen=n.bit_length(),
                )
                action_key = self._action_key(m, a, depth_m + 1, n.bit_length())
                bandit_ucb = self.bandit.ucb(action_key)
                value_features = self._value_features(
                    depth=depth_m + 1,
                    bitlen=n.bit_length(),
                    cov_weighted=cov_weighted,
                    ent_drop_est=ent_drop_est,
                    branch_est=branch_est,
                    surprisal_bits=surprisal_bits,
                    a=a,
                )
                value_pred = self.value_model.predict(value_features)

                cand = Candidate(
                    parent=m,
                    a=a,
                    n=n,
                    depth=depth_m + 1,
                    signature=sig,
                    transition_key=t_key,
                    action_key=action_key,
                    cov_inc=cov_inc,
                    cov_weighted=cov_weighted,
                    ent_drop_est=ent_drop_est,
                    branch_est=branch_est,
                    surprisal_bits=surprisal_bits,
                    base_score=base_score,
                    value_pred=value_pred,
                    bandit_ucb=bandit_ucb,
                    value_features=value_features,
                )
                cand.total_score = base_score + value_pred + bandit_ucb
                candidates.append(cand)

            self._commit_tried_as(m, tried_this_m)
            if m in self.untried_a:
                reinserts.append((prio, tb, m))

        for item in reinserts:
            heapq.heappush(self.frontier, item)

        if not candidates:
            self.rejected += 1
            return

        if self.cfg.accept_score_min is not None:
            kept = [c for c in candidates if c.total_score >= self.cfg.accept_score_min]
            self.reject_reasons["rej_score_threshold"] += (len(candidates) - len(kept))
            candidates = kept
            if not candidates:
                self.rejected += 1
                return

        # Model-predictive rollout only for top pre-ranked candidates.
        if self.cfg.planning_horizon > 0 and self.cfg.planning_width > 0:
            candidates.sort(key=lambda c: c.total_score, reverse=True)
            roll_pool = candidates[: min(self.cfg.planning_candidates, len(candidates))]
            cache: Dict[Tuple[int, int], float] = {}
            for cand in roll_pool:
                cand.plan_score = self._rollout_value(
                    start=cand.n,
                    depth=self.cfg.planning_horizon,
                    width=self.cfg.planning_width,
                    cache=cache,
                )
                cand.total_score += self.cfg.planning_weight * cand.plan_score

        candidates.sort(key=lambda c: c.total_score, reverse=True)

        accepted_this_step = 0
        seen_n: Set[int] = set()
        parent_counts: Dict[int, int] = defaultdict(int)

        # Greedy diversity-aware selection.
        remaining = list(candidates)
        while accepted_this_step < self.cfg.accept_top_k and remaining:
            best_idx = -1
            best_score = -1e100
            for i, cand in enumerate(remaining):
                if cand.n in self.visited or cand.n in seen_n:
                    continue
                adjusted = cand.total_score - self.cfg.diversity_penalty * parent_counts[cand.parent]
                if adjusted > best_score:
                    best_score = adjusted
                    best_idx = i
            if best_idx < 0:
                break

            cand = remaining.pop(best_idx)
            seen_n.add(cand.n)

            rec = self._accept_node(
                cand.n,
                parent=cand.parent,
                a=cand.a,
                depth=cand.depth,
                step=step,
                utility=cand.total_score,
                is_seed=False,
            )
            if rec is None:
                self.reject_reasons["rej_duplicate_n"] += 1
                continue

            realized_reward = self.controller.immediate_score(
                cov_inc=rec.cov_inc,
                cov_weighted=rec.cov_weighted,
                ent_drop=rec.ent_drop,
                branch_est=rec.branch_est,
                surprisal_bits=cand.surprisal_bits,
                a=cand.a,
                bitlen=cand.n.bit_length(),
            )
            realized_reward += self.cfg.gamma * max(0.0, self.priority_score(cand.n))

            self.total_realized_reward += realized_reward
            self.bandit.update(cand.action_key, realized_reward)
            self.transition_model.update(cand.transition_key, cand.a)

            target = realized_reward + self.cfg.gamma * cand.plan_score
            self.value_model.update(cand.value_features, target)
            self.value_updates += 1

            accepted_this_step += 1
            parent_counts[cand.parent] += 1

        if accepted_this_step == 0:
            self.rejected += 1

    def _rollout_value(self, start: int, depth: int, width: int, cache: Dict[Tuple[int, int], float]) -> float:
        key = (start, depth)
        if key in cache:
            return cache[key]
        if depth <= 0:
            return 0.0

        actions = self._rollout_actions(start, width)
        if not actions:
            cache[key] = 0.0
            return 0.0

        best = 0.0
        for gain, child in actions:
            value = gain + self.cfg.gamma * self._rollout_value(child, depth - 1, width, cache)
            if value > best:
                best = value

        cache[key] = best
        return best

    def _rollout_actions(self, m: int, width: int) -> List[Tuple[float, int]]:
        exps = admissible_exponents(m, self.cfg.max_a)
        if not exps:
            return []

        # Small exponents are cheap and often structurally informative,
        # so we bias planning to the head of admissible exponents.
        subset = exps[: max(1, width * 2)]
        out: List[Tuple[float, int]] = []

        for a in subset:
            n = pre_odd(m, a)
            if n is None:
                continue
            if self.cfg.max_bitlen is not None and n.bit_length() > self.cfg.max_bitlen:
                break
            if n in self.visited:
                continue
            if not self._expandable_under_caps(n):
                continue

            cov_inc = self.delta_coverage(n)
            cov_weighted = self.lenses.delta_weighted(n)
            ent_drop = self.sig_tracker.peek_drop(self.signature(n))
            branch = self._branching_estimate(n)
            surprisal = self.transition_model.surprisal_bits(
                self.transition_model.state_key(m, 0),
                a,
                self.cfg.max_a,
            )

            gain = self.controller.immediate_score(
                cov_inc=cov_inc,
                cov_weighted=cov_weighted,
                ent_drop=ent_drop,
                branch_est=branch,
                surprisal_bits=surprisal,
                a=a,
                bitlen=n.bit_length(),
            )
            out.append((gain, n))

        out.sort(key=lambda x: x[0], reverse=True)
        return out[:width]

    # ---------- Node insertion ----------

    def _accept_node(
        self,
        n: int,
        parent: Optional[int],
        a: Optional[int],
        depth: int,
        step: int,
        utility: float,
        is_seed: bool,
    ) -> Optional[AcceptRecord]:
        if n in self.visited:
            return None

        cov_inc = self.delta_coverage(n)
        cov_weighted = self.lenses.delta_weighted(n)

        self.visited.add(n)
        self.info[n] = NodeInfo(parent=parent, a=a, depth=depth, created_step=step, utility=utility)

        self.update_coverage(n)
        sig = self.signature(n)
        ent_drop = self.sig_tracker.add(sig)
        branch_est = self._branching_estimate(n)

        if self.cfg.max_depth is None or depth < self.cfg.max_depth:
            untried = self._build_untried_a(n)
            if untried:
                self.untried_a[n] = untried
                score = self.priority_score(n)
                self._tiebreak += 1
                heapq.heappush(self.frontier, (-score, self._tiebreak, n))

        self.accepted += 1
        self.best_bitlen = max(self.best_bitlen, n.bit_length())
        self.best_depth = max(self.best_depth, depth)

        if self._out_fh and not is_seed:
            rec = {
                "step": step,
                "n": n,
                "parent": parent,
                "a": a,
                "depth": depth,
                "bitlen": n.bit_length(),
                "utility": utility,
                "cov_inc": cov_inc,
                "cov_weighted": cov_weighted,
                "sig_entropy_bits": self.sig_tracker.entropy_bits(),
                "sig_entropy_drop_bits": ent_drop,
                "branch_est": branch_est,
                "controller": {
                    "coverage_gain": self.controller.coverage_gain,
                    "entropy_gain": self.controller.entropy_gain,
                    "exploration_gain": self.controller.exploration_gain,
                    "cost_gain": self.controller.cost_gain,
                },
            }
            self._out_fh.write(json.dumps(rec) + "\n")

        return AcceptRecord(
            cov_inc=cov_inc,
            cov_weighted=cov_weighted,
            ent_drop=ent_drop,
            branch_est=branch_est,
        )

    # ---------- Reporting ----------

    def _coverage_summary(self) -> List[Tuple[int, int]]:
        return self.lenses.summary()

    def certificate(self, n: int, limit: int = 10000) -> List[int]:
        if n not in self.info:
            return []
        seq: List[int] = []
        cur = n
        steps = 0
        while True:
            inf = self.info[cur]
            if inf.parent is None:
                break
            assert inf.a is not None
            seq.append(inf.a)
            cur = inf.parent
            steps += 1
            if steps > limit:
                break
        seq.reverse()
        return seq

    def _report(self, step: int, t0: float, final: bool = False):
        dt = time.time() - t0
        H = self.sig_tracker.entropy_bits()
        cov = self._coverage_summary()
        cov_small = cov[:8]
        cov_large = cov[-8:] if len(cov) > 8 else []

        print("=" * 80)
        print("FINAL REPORT" if final else f"REPORT @ step={step}")
        if self.stop_reason:
            print(f"stop_reason={self.stop_reason}")
        print(f"elapsed_sec={dt:.2f}  visited_odds={len(self.visited)}  frontier={len(self.frontier)}")
        print(f"accepted={self.accepted}  rejected_steps={self.rejected}")
        print(f"max_depth={self.best_depth}  max_bitlen={self.best_bitlen}")
        print(f"signature_entropy_bits={H:.6f}  unique_signatures={len(self.sig_tracker.counts)}")
        if self.cfg.no_progress_k is not None:
            print(f"no_progress_streak={self.no_progress_streak}  no_progress_k={self.cfg.no_progress_k}")

        mean_reward = 0.0
        denom = max(1, self.accepted - 1)
        if denom > 0:
            mean_reward = self.total_realized_reward / denom
        print(
            "controller="
            f"(cov={self.controller.coverage_gain:.3f}, ent={self.controller.entropy_gain:.3f}, "
            f"explore={self.controller.exploration_gain:.3f}, cost={self.controller.cost_gain:.3f})"
        )
        print(
            f"learning: mean_realized_reward={mean_reward:.6f}  bandit_actions={len(self.bandit.pulls)}  "
            f"value_updates={self.value_updates}  value_weight_norm={self.value_model.weight_norm():.6f}"
        )
        print("-" * 80)

        if self.reject_reasons:
            print("Rejection reasons:")
            for k in sorted(self.reject_reasons.keys()):
                print(f"  {k}={self.reject_reasons[k]}")
            print("-" * 80)

        print("Coverage |R(M)| (small moduli):")
        print("  " + "  ".join([f"M={M}: {k}" for (M, k) in cov_small]))
        if cov_large:
            print("Coverage |R(M)| (large moduli):")
            print("  " + "  ".join([f"M={M}: {k}" for (M, k) in cov_large]))

        sample_nodes = sorted(self.visited)
        if len(sample_nodes) > 10:
            sample_nodes = sample_nodes[:5] + sample_nodes[-5:]

        print("-" * 80)
        print("Sample certificates (odd-only inverse exponents a-sequence):")
        for n in sample_nodes[:8]:
            seq = self.certificate(n)
            seq_str: object = seq if len(seq) <= 20 else (seq[:10] + ["..."] + seq[-9:])
            util = self.info[n].utility
            print(f"  n={n:<8} depth={self.info[n].depth:<4} utility={util:>9.4f} a_seq={seq_str}")

        print("=" * 80)


# -----------------------------
# CLI
# -----------------------------

def parse_args() -> CyberConfig:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--max-nodes", type=int, default=200000)
    ap.add_argument("--max-a", type=int, default=40)

    ap.add_argument("--p-max", type=int, default=6)
    ap.add_argument("--q-max", type=int, default=4)

    ap.add_argument("--frontier-samples", type=int, default=24)
    ap.add_argument("--top-a-per-m", type=int, default=10)

    ap.add_argument("--lambda-cov", type=float, default=1.0)
    ap.add_argument("--lambda-ent", type=float, default=0.25)
    ap.add_argument("--lambda-a", type=float, default=0.01)
    ap.add_argument("--lambda-cost", type=float, default=0.02)

    ap.add_argument("--report-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out-jsonl", type=str, default=None)
    ap.add_argument("--random-seed", type=int, default=7)

    ap.add_argument("--max-depth", type=int, default=None)
    ap.add_argument("--max-bitlen", type=int, default=49)

    ap.add_argument("--accept-top-k", type=int, default=1)
    ap.add_argument("--accept-score-min", type=float, default=None)
    ap.add_argument("--diversity-penalty", type=float, default=0.12)
    ap.add_argument("--no-progress-k", type=int, default=1000)

    ap.add_argument("--target", type=int, default=None)
    ap.add_argument("--target-max-steps", type=int, default=100000)

    ap.add_argument("--planning-horizon", type=int, default=2)
    ap.add_argument("--planning-width", type=int, default=3)
    ap.add_argument("--planning-candidates", type=int, default=48)
    ap.add_argument("--planning-weight", type=float, default=0.45)
    ap.add_argument("--gamma", type=float, default=0.92)

    ap.add_argument("--bandit-c", type=float, default=0.80)
    ap.add_argument("--value-lr", type=float, default=0.04)
    ap.add_argument("--value-l2", type=float, default=2e-4)

    ap.add_argument("--adaptation-rate", type=float, default=0.08)
    ap.add_argument("--target-frontier", type=int, default=128)
    ap.add_argument("--target-entropy-rate", type=float, default=0.01)

    args = ap.parse_args()
    return CyberConfig(
        steps=args.steps,
        max_nodes=args.max_nodes,
        max_a=args.max_a,
        p_max=args.p_max,
        q_max=args.q_max,
        frontier_samples=args.frontier_samples,
        top_a_per_m=args.top_a_per_m,
        lambda_cov=args.lambda_cov,
        lambda_ent=args.lambda_ent,
        lambda_a=args.lambda_a,
        lambda_cost=args.lambda_cost,
        frontier_novelty_boost=1.0,
        frontier_size_penalty=0.0,
        report_every=args.report_every,
        seed=args.seed,
        out_jsonl=args.out_jsonl,
        random_seed=args.random_seed,
        max_depth=args.max_depth,
        max_bitlen=args.max_bitlen,
        accept_top_k=args.accept_top_k,
        accept_score_min=args.accept_score_min,
        diversity_penalty=args.diversity_penalty,
        no_progress_k=args.no_progress_k,
        target=args.target,
        target_max_steps=args.target_max_steps,
        planning_horizon=args.planning_horizon,
        planning_width=args.planning_width,
        planning_candidates=args.planning_candidates,
        planning_weight=args.planning_weight,
        gamma=args.gamma,
        bandit_c=args.bandit_c,
        value_lr=args.value_lr,
        value_l2=args.value_l2,
        adaptation_rate=args.adaptation_rate,
        target_frontier=args.target_frontier,
        target_entropy_rate=args.target_entropy_rate,
    )


def _format_seq(seq: List[int], max_len: int = 40) -> str:
    if len(seq) <= max_len:
        return str(seq)
    head = ", ".join(str(x) for x in seq[:10])
    tail = ", ".join(str(x) for x in seq[-10:])
    return f"[{head}, ..., {tail}]"


def main():
    cfg = parse_args()

    if cfg.target is not None:
        a_seq, ok = odd_only_forward_exponents(cfg.target, cfg.target_max_steps)
        print("=" * 80)
        print("TARGET BUILD (ODD-ONLY)")
        print(f"target={cfg.target}")
        print(f"forward_steps={len(a_seq)}  reached_one={ok}")
        print(f"forward_a_seq={_format_seq(a_seq)}")
        if ok:
            path = inverse_path_from_base(a_seq)
            print(f"inverse_path_len={len(path) - 1}")
            print(f"inverse_path={_format_seq(path)}")
        else:
            print("forward trajectory did not reach 1 within the step limit.")
        print("=" * 80)
        return

    ex = CyberCollatzExplorer(cfg)
    ex.run()


if __name__ == "__main__":
    main()
