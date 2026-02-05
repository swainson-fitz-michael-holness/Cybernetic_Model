#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CYBERNETIC INVERSE COLLATZ EXPLORER (ODD-ONLY)

We explore the inverse graph of the odd-only Collatz map:
  U(n) = (3n+1) / 2^{v2(3n+1)}   for odd n.

Inverse-odd predecessor generator:
  Given odd target m and integer a >= 1,
    n = (2^a * m - 1) / 3
  is an integer predecessor iff 2^a*m ≡ 1 (mod 3).
Since 2^a mod 3 has period 2:
  - if m ≡ 1 (mod 3), then a must be even
  - if m ≡ 2 (mod 3), then a must be odd
(If m ≡ 0 mod 3, there is no odd predecessor in this odd-only graph.)

Cybernetic objective per accepted node n:
  J = λ_cov * ΔCoverage + λ_ent * ΔEntropyDrop - λ_a * a - λ_cost * Cost

Coverage: residues hit across moduli M = 2^p * 3^q ("lenses").
EntropyDrop: drop in entropy of signature distribution after adding n.
Signature: vector (n mod M_i) across a chosen set of moduli, hashed as a tuple.

Frontier semantics: nodes are kept only while they have untried admissible exponents.
Stop rule: halt when frontier empties or no tracked progress for K proposals.

This is NOT a proof engine; it's a structure-capturing explorer that:
  - emits certificates (exponent sequences),
  - measures growth through coverage lenses,
  - measures compressibility through entropy dynamics,
  - steers decisions with a feedback controller.

Works well on Apple Silicon / CPython. No third-party deps.

Usage example:
  python cyber_collatz_explorer.py --steps 20000 --max-a 40 --p-max 6 --q-max 4 --report-every 500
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

def v2(x: int) -> int:
    """2-adic valuation v2(x): largest k such that 2^k divides x. Assumes x>0."""
    # Fast for Python ints: count trailing zeros via bit_length trick
    return (x & -x).bit_length() - 1

def odd_only_forward_U(n: int) -> int:
    """Compute U(n) for odd n: (3n+1)/2^{v2(3n+1)} -> odd."""
    assert n > 0 and (n & 1) == 1
    t = 3 * n + 1
    a = v2(t)
    return t >> a

def admissible_exponents(m: int, max_a: int) -> List[int]:
    """
    Return admissible a in [1..max_a] such that 2^a*m ≡ 1 (mod 3),
    using parity rule based on m mod 3.
    """
    r = m % 3
    if r == 0:
        return []
    if r == 1:
        # a even
        start = 2
        step = 2
    else:
        # r == 2: a odd
        start = 1
        step = 2
    return list(range(start, max_a + 1, step))

def pre_odd(m: int, a: int) -> Optional[int]:
    """
    Candidate odd predecessor: n=(2^a*m - 1)/3
    Returns n if it is a positive odd integer, else None.
    """
    # Use shifting for 2^a:
    num = (m << a) - 1
    # Must be divisible by 3 (admissible_exponents ensures it, but keep safe)
    if num % 3 != 0:
        return None
    n = num // 3
    if n <= 0 or (n & 1) == 0:
        return None
    return n


# -----------------------------
# Entropy tracking (incremental)
# -----------------------------

@dc.dataclass
class EntropyTracker:
    """
    Track entropy of a discrete distribution over tokens with counts c_i.

    Maintain:
      N = total count
      S = sum_i c_i * ln(c_i)

    Entropy (nats):
      H = ln(N) - (1/N) * S

    Entropy (bits):
      H2 = H / ln(2)

    When incrementing a token from c -> c+1:
      S += (c+1)ln(c+1) - c ln(c)
      N += 1
    """
    counts: Dict[Tuple[int, ...], int] = dc.field(default_factory=dict)
    N: int = 0
    S: float = 0.0

    def entropy_bits(self) -> float:
        if self.N <= 1:
            return 0.0
        H_nats = math.log(self.N) - (self.S / self.N)
        return H_nats / math.log(2)

    def add(self, token: Tuple[int, ...]) -> float:
        """
        Add one observation of token.
        Returns entropy drop: H_before - H_after (bits).
        """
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


# -----------------------------
# Explorer state and logic
# -----------------------------

@dc.dataclass
class NodeInfo:
    parent: Optional[int]     # parent m in odd-only inverse graph
    a: Optional[int]          # exponent used to generate this node from parent
    depth: int                # number of inverse-odd steps from base
    created_step: int         # step index when created


@dc.dataclass
class CyberConfig:
    steps: int = 20000
    max_nodes: int = 200000
    max_a: int = 40

    # Lenses for coverage: moduli 2^p * 3^q
    p_max: int = 6
    q_max: int = 4

    # Controller sampling
    frontier_samples: int = 24    # sample this many frontier nodes per step (approx)
    top_a_per_m: int = 10         # evaluate this many a's per sampled m

    # Objective weights
    lambda_cov: float = 1.0
    lambda_ent: float = 0.25
    lambda_a: float = 0.01
    lambda_cost: float = 0.02

    # Frontier scoring weights
    frontier_novelty_boost: float = 1.0
    frontier_size_penalty: float = 0.0  # optional

    # Reporting / output
    report_every: int = 500
    seed: int = 1
    out_jsonl: Optional[str] = None
    random_seed: int = 7

    # Safety/limits
    max_depth: Optional[int] = None       # optionally cap inverse-odd depth
    max_bitlen: Optional[int] = 49        # cap n.bit_length() (finite admissible set)

    # Acceptance policy
    accept_top_k: int = 1
    accept_score_min: Optional[float] = None

    # Stop rule
    no_progress_k: Optional[int] = 1000


class CyberCollatzExplorer:
    def __init__(self, cfg: CyberConfig):
        self.cfg = cfg
        random.seed(cfg.random_seed)

        # Build moduli
        self.moduli: List[int] = []
        for p in range(0, cfg.p_max + 1):
            pow2 = 1 << p
            pow3 = 1
            for q in range(0, cfg.q_max + 1):
                self.moduli.append(pow2 * pow3)
                pow3 *= 3

        # Coverage sets for each modulus
        self.coverage: Dict[int, Set[int]] = {M: set() for M in self.moduli}

        # Signature entropy tracker
        self.sig_tracker = EntropyTracker()

        # Visited odd nodes
        self.visited: Set[int] = set()
        self.info: Dict[int, NodeInfo] = {}

        # Frontier priority queue: (priority, tiebreak, node)
        self.frontier: List[Tuple[float, int, int]] = []
        self._tiebreak = 0
        # Untried admissible exponents per node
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

        # Output
        self._out_fh = None
        if cfg.out_jsonl:
            os.makedirs(os.path.dirname(cfg.out_jsonl) or ".", exist_ok=True)
            self._out_fh = open(cfg.out_jsonl, "w", encoding="utf-8")

        # Initialize with base odd representative of the cycle
        seed = cfg.seed
        if seed <= 0 or (seed & 1) == 0:
            raise ValueError("Seed must be a positive odd integer (use 1 for Collatz base cycle).")
        self._accept_node(seed, parent=None, a=None, depth=0, step=0, is_seed=True)

    def close(self):
        if self._out_fh:
            self._out_fh.close()

    # ---------- Feature and scoring helpers ----------

    def signature(self, n: int) -> Tuple[int, ...]:
        return tuple(n % M for M in self.moduli)

    def delta_coverage(self, n: int) -> int:
        """How many new residues across all moduli would n add?"""
        inc = 0
        for M in self.moduli:
            r = n % M
            if r not in self.coverage[M]:
                inc += 1
        return inc

    def update_coverage(self, n: int) -> None:
        for M in self.moduli:
            self.coverage[M].add(n % M)

    def cost(self, n: int) -> float:
        """Cost proxy: bit length (log2 scale)."""
        return float(n.bit_length())

    def priority_score(self, n: int) -> float:
        """
        Priority for putting node back on frontier.
        Higher priority => earlier expansion.
        We'll store negative in heap (min-heap).
        """
        # Novelty proxy: how much it expands coverage right now
        nov = self.delta_coverage(n)
        # Light size penalty optional
        size_pen = self.cfg.frontier_size_penalty * (n.bit_length())
        score = self.cfg.frontier_novelty_boost * nov - size_pen
        return score

    def objective(self, n: int, sig: Tuple[int, ...], ent_drop_est: float, cov_inc: int, a: int) -> float:
        return (
            self.cfg.lambda_cov * cov_inc
            + self.cfg.lambda_ent * ent_drop_est
            - self.cfg.lambda_a * float(a)
            - self.cfg.lambda_cost * self.cost(n)
        )

    def _progress_signature(self) -> Tuple:
        cov_vec = tuple(len(self.coverage[M]) for M in self.moduli)
        return (self.accepted, len(self.visited), len(self.sig_tracker.counts), cov_vec)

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

    def _take_untried_as(self, m: int, k: int) -> List[int]:
        untried = self.untried_a.get(m)
        if not untried:
            return []
        take = min(k, len(untried))
        if take <= 0:
            return []
        # Bias toward small a, then sample randomly from the remainder.
        small_n = max(1, take // 2)
        small_n = min(small_n, len(untried))
        chosen = untried[:small_n]
        del untried[:small_n]
        remaining = take - len(chosen)
        for _ in range(remaining):
            if not untried:
                break
            idx = random.randrange(len(untried))
            chosen.append(untried.pop(idx))
        if not untried:
            self.untried_a.pop(m, None)
        return chosen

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
                # No-progress stop rule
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
        # SENSE: frontier availability
        if not self.frontier:
            # Nothing to expand
            return

        # DECIDE: sample some frontier nodes without destroying PQ structure too much.
        # We'll pop a few top candidates and then push them back (unless expanded).
        sample = []
        k = min(self.cfg.frontier_samples, len(self.frontier))
        for _ in range(k):
            prio, tb, m = heapq.heappop(self.frontier)
            sample.append((prio, tb, m))

        # Evaluate candidate actions across sampled nodes
        candidates: List[Tuple[float, int, int, int, Tuple[int, ...], int, float]] = []

        reinserts: List[Tuple[float, int, int]] = []
        for prio, tb, m in sample:
            # Optional max depth cap
            depth_m = self.info[m].depth
            if self.cfg.max_depth is not None and depth_m >= self.cfg.max_depth:
                self.reject_reasons["rej_depth"] += 1
                continue

            # Skip stale frontier nodes with no remaining admissible a's
            if m not in self.untried_a:
                continue

            chosen = self._take_untried_as(m, self.cfg.top_a_per_m)
            if m in self.untried_a:
                reinserts.append((prio, tb, m))

            for a in chosen:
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

                # sanity: verify forward odd-only map
                if odd_only_forward_U(n) != m:
                    # Should not happen if math is correct
                    self.reject_reasons["rej_not_integer"] += 1
                    continue

                cov_inc = self.delta_coverage(n)
                sig = self.signature(n)

                # Estimate entropy drop if we were to add this signature.
                # We can simulate cheaply: entropy drop depends on token count change.
                ent_drop_est = self._entropy_drop_estimate(sig)

                J = self.objective(n, sig, ent_drop_est, cov_inc, a)

                candidates.append((J, n, m, a, sig, cov_inc, ent_drop_est))

        # Push back sampled nodes that are still expandable.
        for item in reinserts:
            heapq.heappush(self.frontier, item)

        # ACT: accept candidates (top-k) if found
        if not candidates:
            self.rejected += 1
            return

        candidates.sort(key=lambda x: x[0], reverse=True)
        if self.cfg.accept_score_min is not None:
            kept = [c for c in candidates if c[0] >= self.cfg.accept_score_min]
            self.reject_reasons["rej_signature_policy"] += (len(candidates) - len(kept))
            candidates = kept

        if not candidates:
            self.rejected += 1
            return

        accepted_this_step = 0
        seen_n: Set[int] = set()
        for J, n, m, a, sig, cov_inc, ent_drop_est in candidates:
            if accepted_this_step >= self.cfg.accept_top_k:
                break
            if n in self.visited or n in seen_n:
                self.reject_reasons["rej_duplicate_n"] += 1
                continue
            seen_n.add(n)
            self._accept_node(n, parent=m, a=a, depth=self.info[m].depth + 1, step=step, is_seed=False)
            accepted_this_step += 1

        if accepted_this_step == 0:
            self.rejected += 1

    def _entropy_drop_estimate(self, token: Tuple[int, ...]) -> float:
        """
        Fast estimate of entropy drop without mutating the tracker.
        We compute exact drop using the same (N,S) incremental formula by peeking counts.
        """
        tr = self.sig_tracker
        # Current
        N = tr.N
        S = tr.S
        if N <= 1:
            H_before = 0.0
        else:
            H_before = (math.log(N) - S / N) / math.log(2)

        c = tr.counts.get(token, 0)
        # Update S'
        S2 = S
        if c > 0:
            S2 -= c * math.log(c)
        c2 = c + 1
        S2 += c2 * math.log(c2)
        N2 = N + 1

        if N2 <= 1:
            H_after = 0.0
        else:
            H_after = (math.log(N2) - S2 / N2) / math.log(2)

        return H_before - H_after

    # ---------- Node insertion / learning ----------

    def _accept_node(self, n: int, parent: Optional[int], a: Optional[int], depth: int, step: int, is_seed: bool):
        if n in self.visited:
            return
        self.visited.add(n)
        self.info[n] = NodeInfo(parent=parent, a=a, depth=depth, created_step=step)

        # Update coverage
        self.update_coverage(n)

        # Update signature entropy tracker
        sig = self.signature(n)
        ent_drop = self.sig_tracker.add(sig)

        # Push to frontier for future expansion (only if expandable)
        if self.cfg.max_depth is None or depth < self.cfg.max_depth:
            untried = self._build_untried_a(n)
            if untried:
                self.untried_a[n] = untried
                score = self.priority_score(n)
                # heapq is min-heap; store negative score to pop max score first
                self._tiebreak += 1
                heapq.heappush(self.frontier, (-score, self._tiebreak, n))

        self.accepted += 1
        self.best_bitlen = max(self.best_bitlen, n.bit_length())
        self.best_depth = max(self.best_depth, depth)

        # Emit record
        if self._out_fh and not is_seed:
            rec = {
                "step": step,
                "n": n,
                "parent": parent,
                "a": a,
                "depth": depth,
                "bitlen": n.bit_length(),
                "sig_entropy_bits": self.sig_tracker.entropy_bits(),
                "sig_entropy_drop_bits": ent_drop,
            }
            self._out_fh.write(json.dumps(rec) + "\n")

    # ---------- Reporting ----------

    def _coverage_summary(self) -> List[Tuple[int, int]]:
        """Return list of (M, |R(M)|) for moduli, sorted by M."""
        out = []
        for M in sorted(self.moduli):
            out.append((M, len(self.coverage[M])))
        return out

    def certificate(self, n: int, limit: int = 10_000) -> List[int]:
        """Return exponent sequence a_1..a_k from base(1) to n (odd-only inverse certificate)."""
        if n not in self.info:
            return []
        seq = []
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

        # Compact coverage view: show a few smallest and a few largest moduli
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

        # Show a few sample nodes and their certificates
        sample_nodes = sorted(list(self.visited))[:5] + sorted(list(self.visited))[-5:] if len(self.visited) >= 10 else sorted(list(self.visited))
        print("-" * 80)
        print("Sample certificates (odd-only inverse exponents a-sequence):")
        for n in sample_nodes[:8]:
            seq = self.certificate(n)
            seq_str = seq if len(seq) <= 20 else (seq[:10] + ["..."] + seq[-9:])
            print(f"  n={n:<8} depth={self.info[n].depth:<4} a_seq={seq_str}")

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
    ap.add_argument("--no-progress-k", type=int, default=1000)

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
        report_every=args.report_every,
        seed=args.seed,
        out_jsonl=args.out_jsonl,
        random_seed=args.random_seed,
        max_depth=args.max_depth,
        max_bitlen=args.max_bitlen,
        accept_top_k=args.accept_top_k,
        accept_score_min=args.accept_score_min,
        no_progress_k=args.no_progress_k,
    )


def main():
    cfg = parse_args()
    ex = CyberCollatzExplorer(cfg)
    ex.run()


if __name__ == "__main__":
    main()
