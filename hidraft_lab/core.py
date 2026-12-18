"""HiDraft simulation: hierarchical drafter KV for long-context speculative decoding.

Model of arXiv:2612.14420. A sliding-window drafter cannot read distant
context, so its per-token acceptance falls when the next token depends on
distant "needle" pages. HiDraft lets the target's attention (computed during
each verification pass) select a small budget of distant pages for the
drafter; unselected pages live in host DRAM and selected ones are fetched
while verification runs, so the fetch is hidden behind verify latency.

Synthetic world
---------------
* Distant context = ``n_pages`` pages. Page relevance for the current round
  follows a Zipf-like profile over a drifting ranking: a few needle pages
  carry most of the distant signal.
* A fraction ``f_distant`` of the next-token signal lives in distant pages;
  the rest is inside the sliding window (always visible).
* Drafter acceptance per token: ``alpha = alpha_full - drop * f_distant *
  (1 - captured)`` where ``captured`` is the share of distant relevance mass
  on visible pages and ``drop`` scales how much missing signal hurts.
  ``alpha_full`` is acceptance with the whole context visible.
* Accepted length for a chain of ``gamma`` draft tokens (iid acceptance,
  plus the bonus token): ``(1 - alpha**(gamma+1)) / (1 - alpha)``.
* Selection strategies for a page budget ``B``: oracle (true current
  relevance), target-attention (relevance from ``lag`` rounds ago observed
  with lognormal noise -- the realistic HiDraft path, since selection happens
  during the previous verification), random, and recency.
* Costs: draft time grows with visible pages (window + B) vs window alone;
  fetch time = newly selected (non-resident) pages * page_bytes / bandwidth,
  exposed only beyond the verify time it overlaps; GPU memory = window + B
  pages vs window + all pages for a full-attention drafter, so concurrent
  requests scale inversely with resident pages.

Everything is pure Python, seeded, and deterministic.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


# --------------------------------------------------------------------------
# Relevance profiles
# --------------------------------------------------------------------------

def zipf_weights(n: int, s: float) -> list[float]:
    """Normalised Zipf weights w_i ~ (i+1)^-s for i in 0..n-1 (descending)."""
    if n <= 0:
        return []
    raw = [(i + 1) ** (-s) for i in range(n)]
    tot = sum(raw)
    return [w / tot for w in raw]


def captured_mass(weights: list[float], visible: set[int]) -> float:
    """Share of relevance mass sitting on visible pages."""
    return sum(weights[i] for i in visible)


def top_b(scores: list[float], b: int) -> set[int]:
    """Indices of the b largest scores (ties broken by index)."""
    if b <= 0:
        return set()
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return set(order[:b])


# --------------------------------------------------------------------------
# Acceptance model
# --------------------------------------------------------------------------

def acceptance(alpha_full: float, drop: float, f_distant: float,
               captured: float) -> float:
    """Per-token draft acceptance given captured distant-signal share."""
    a = alpha_full - drop * f_distant * (1.0 - captured)
    return min(0.999, max(0.0, a))


def accepted_length(alpha: float, gamma: int) -> float:
    """Expected tokens per round for a chain of gamma drafts + bonus token."""
    if alpha >= 1.0:
        return float(gamma + 1)
    return (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)


def greedy_verify(draft: list[int], target_greedy: list[int]) -> list[int]:
    """Lossless greedy verification: output is always a target prefix.

    Accepts the longest draft prefix matching the target's greedy tokens,
    then appends the target's next token (bonus / correction). Whatever the
    drafter saw -- window, selected pages, nothing -- the emitted tokens are
    exactly the target's greedy sequence.
    """
    out = []
    for d, t in zip(draft, target_greedy):
        if d == t:
            out.append(d)
        else:
            out.append(t)
            return out
    if len(target_greedy) > len(draft):
        out.append(target_greedy[len(draft)])
    return out


# --------------------------------------------------------------------------
# Cost model
# --------------------------------------------------------------------------

@dataclass
class CostModel:
    window_pages: int = 32          # sliding window resident pages
    draft_page_cost: float = 0.004  # draft time per visible page (units: verify=1)
    draft_fixed: float = 0.10       # draft time independent of pages
    verify_time: float = 1.0        # target verification pass
    page_bytes_mb: float = 2.0      # KV bytes per page (MB)
    bandwidth_gb_s: float = 32.0    # host->GPU fetch bandwidth
    verify_ms: float = 8.0          # wall time of one verify pass

    def draft_time(self, visible_pages: int) -> float:
        return self.draft_fixed + self.draft_page_cost * visible_pages

    def fetch_ms(self, n_new_pages: int) -> float:
        return n_new_pages * self.page_bytes_mb / (self.bandwidth_gb_s * 1e3) * 1e3

    def exposed_fetch(self, n_new_pages: int) -> float:
        """Fetch time not hidden behind verification, in verify-time units."""
        exposed_ms = max(0.0, self.fetch_ms(n_new_pages) - self.verify_ms)
        return exposed_ms / self.verify_ms * self.verify_time

    def round_time(self, visible_pages: int, n_new_pages: int) -> float:
        return (self.draft_time(visible_pages) + self.verify_time
                + self.exposed_fetch(n_new_pages))

    def resident_pages(self, budget: int) -> int:
        return self.window_pages + budget


def concurrent_requests(cost: CostModel, budget: int, n_pages: int,
                        gpu_page_capacity: int) -> float:
    """Requests that fit when each keeps window+budget pages on GPU."""
    return gpu_page_capacity / cost.resident_pages(budget)


# --------------------------------------------------------------------------
# Round-by-round simulation with drifting needle ranking
# --------------------------------------------------------------------------

@dataclass
class SimConfig:
    n_pages: int = 1024        # distant pages (256K ctx / 256 tok per page ~ 1024)
    zipf_s: float = 1.1       # needle concentration
    f_distant: float = 0.55   # share of signal in distant pages
    alpha_full: float = 0.85   # acceptance with full context
    drop: float = 0.35         # calibrated: sliding length falls ~43% vs full
    gamma: int = 8             # draft chain length
    budget: int = 32           # selected distant pages (HiDraft)
    noise_sigma: float = 0.6   # target-attention score noise (log space)
    lag: int = 1               # selection uses relevance from `lag` rounds ago
    drift: float = 0.08        # per-round probability a needle rank swaps
    rounds: int = 400
    seed: int = 0
    cost: CostModel = field(default_factory=CostModel)


@dataclass
class SimResult:
    strategy: str
    mean_captured: float
    mean_alpha: float
    mean_length: float
    mean_round_time: float
    tokens_per_time: float
    needle_recall: float      # top-1 needle page visible
    mean_churn: float          # newly fetched pages per round
    resident_pages: int


def _drift_ranking(ranking: list[int], rng: random.Random, drift: float) -> None:
    """Topic jumps: a top-ranked needle page trades places with a random page.

    ``drift`` scales expected jumps per round (drift=0.08 -> ~4 jumps among
    the top 64 ranks), so a selection made ``lag`` rounds ago goes stale.
    """
    n = len(ranking)
    jumps = int(drift * 50)
    top = min(64, n)
    for _ in range(jumps):
        i = rng.randrange(top)
        j = rng.randrange(n)
        ranking[i], ranking[j] = ranking[j], ranking[i]


def simulate(cfg: SimConfig, strategy: str) -> SimResult:
    """Simulate one selection strategy.

    Strategies: 'sliding' (no distant pages), 'full' (all pages resident),
    'oracle' (top-B true current relevance), 'hidraft' (top-B noisy scores
    from `lag` rounds ago), 'random' (B random pages), 'recency' (B newest).
    """
    rng = random.Random(cfg.seed)
    n = cfg.n_pages
    profile = zipf_weights(n, cfg.zipf_s)     # weight by rank
    ranking = list(range(n))                  # ranking[rank] = page id
    rng.shuffle(ranking)

    # History of true per-page weights, for lagged selection.
    history: list[list[float]] = []

    def current_weights() -> list[float]:
        w = [0.0] * n
        for rank, page in enumerate(ranking):
            w[page] = profile[rank]
        return w

    resident: set[int] = set()
    tot_cap = tot_alpha = tot_len = tot_time = tot_churn = 0.0
    needle_hits = 0

    for _ in range(cfg.rounds):
        w = current_weights()
        history.append(w)
        needle = ranking[0]

        if strategy == "sliding":
            visible: set[int] = set()
        elif strategy == "full":
            visible = set(range(n))
        elif strategy == "oracle":
            visible = top_b(w, cfg.budget)
        elif strategy == "hidraft":
            past = history[max(0, len(history) - 1 - cfg.lag)]
            scores = [past[i] * math.exp(rng.gauss(0.0, cfg.noise_sigma))
                      if past[i] > 0 else 0.0 for i in range(n)]
            visible = top_b(scores, cfg.budget)
        elif strategy == "random":
            visible = set(rng.sample(range(n), min(cfg.budget, n)))
        elif strategy == "recency":
            visible = set(range(max(0, n - cfg.budget), n))
        else:
            raise ValueError(f"unknown strategy {strategy!r}")

        cap = captured_mass(w, visible)
        alpha = acceptance(cfg.alpha_full, cfg.drop, cfg.f_distant, cap)
        length = accepted_length(alpha, cfg.gamma)

        if strategy == "full":
            churn = 0
            visible_count = cfg.cost.window_pages + n
        elif strategy == "sliding":
            churn = 0
            visible_count = cfg.cost.window_pages
        else:
            churn = len(visible - resident)
            visible_count = cfg.cost.window_pages + len(visible)
        resident = set(visible)

        tot_cap += cap
        tot_alpha += alpha
        tot_len += length
        tot_time += cfg.cost.round_time(visible_count, churn)
        tot_churn += churn
        needle_hits += 1 if needle in visible else 0

        _drift_ranking(ranking, rng, cfg.drift)

    r = cfg.rounds
    resident_pages = (cfg.cost.window_pages + n if strategy == "full"
                      else cfg.cost.window_pages if strategy == "sliding"
                      else cfg.cost.window_pages + cfg.budget)
    return SimResult(
        strategy=strategy,
        mean_captured=tot_cap / r,
        mean_alpha=tot_alpha / r,
        mean_length=tot_len / r,
        mean_round_time=tot_time / r,
        tokens_per_time=(tot_len / r) / (tot_time / r),
        needle_recall=needle_hits / r,
        mean_churn=tot_churn / r,
        resident_pages=resident_pages,
    )


def run_strategies(cfg: SimConfig,
                   strategies=("sliding", "full", "oracle", "hidraft",
                               "random", "recency")) -> dict[str, SimResult]:
    return {s: simulate(cfg, s) for s in strategies}


# --------------------------------------------------------------------------
# Inverting the paper's headline numbers
# --------------------------------------------------------------------------

def implied_alpha_from_length(length: float, gamma: int) -> float:
    """Solve accepted_length(alpha, gamma) = length for alpha (bisection)."""
    lo, hi = 0.0, 0.999999
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if accepted_length(mid, gamma) < length:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
