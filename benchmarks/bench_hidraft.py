"""Benchmark hidraft-lab: 10 tables. Run: python3 benchmarks/bench_hidraft.py"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hidraft_lab.core import (CostModel, SimConfig, accepted_length,
                              concurrent_requests, implied_alpha_from_length,
                              run_strategies, simulate)

def hdr(t): print(f"\n=== {t} ===")

# 1. Strategies at default (256K-ish: 1024 distant pages, budget 32)
hdr("1. Strategies (n_pages=1024, B=32, gamma=8)")
res = run_strategies(SimConfig())
print(f"{'strategy':9s} {'captured':>8s} {'alpha':>6s} {'length':>7s} "
      f"{'tok/time':>8s} {'needle':>7s} {'churn':>6s} {'resident':>8s}")
for k, v in res.items():
    print(f"{k:9s} {v.mean_captured:8.3f} {v.mean_alpha:6.3f} {v.mean_length:7.3f} "
          f"{v.tokens_per_time:8.3f} {v.needle_recall:7.3f} {v.mean_churn:6.1f} "
          f"{v.resident_pages:8d}")
print(f"sliding length fall vs full: {1 - res['sliding'].mean_length/res['full'].mean_length:.1%} "
      f"(paper: up to 43% at 256K)")
print(f"hidraft decode vs sliding: {res['hidraft'].tokens_per_time/res['sliding'].tokens_per_time:.2f}x "
      f"(paper: up to 2.6x); vs full-attention drafter: "
      f"{res['hidraft'].tokens_per_time/res['full'].tokens_per_time:.2f}x")

# 2. Context length sweep: sliding fall grows, hidraft budget fixed
hdr("2. Context sweep (B=32 fixed)")
for n in (64, 256, 1024, 4096, 16384):
    r = run_strategies(SimConfig(n_pages=n, rounds=250),
                       ("sliding", "full", "hidraft"))
    print(f"pages={n:6d} sliding_len={r['sliding'].mean_length:.3f} "
          f"hidraft_len={r['hidraft'].mean_length:.3f} captured={r['hidraft'].mean_captured:.3f} "
          f"hidraft/sliding tok/time={r['hidraft'].tokens_per_time/r['sliding'].tokens_per_time:.2f}x "
          f"full tok/time={r['full'].tokens_per_time:.3f}")

# 3. Page budget sweep
hdr("3. Page budget sweep (n_pages=1024)")
for b in (0, 2, 4, 8, 16, 32, 64, 128, 256):
    v = simulate(SimConfig(budget=b, rounds=250), "hidraft")
    print(f"B={b:4d} captured={v.mean_captured:.3f} length={v.mean_length:.3f} "
          f"tok/time={v.tokens_per_time:.3f} churn={v.mean_churn:.1f} resident={v.resident_pages}")

# 4. Needle concentration (Zipf s)
hdr("4. Needle concentration Zipf s (B=32)")
for s in (0.0, 0.5, 0.8, 1.1, 1.5, 2.0):
    v = simulate(SimConfig(zipf_s=s, rounds=250), "hidraft")
    o = simulate(SimConfig(zipf_s=s, rounds=250), "oracle")
    print(f"s={s:.1f} captured hidraft={v.mean_captured:.3f} oracle={o.mean_captured:.3f} "
          f"length={v.mean_length:.3f} needle_recall={v.needle_recall:.3f}")

# 5. Selection noise (target attention quality)
hdr("5. Selection noise sigma (B=32)")
for sig in (0.0, 0.3, 0.6, 1.0, 1.5, 2.5):
    v = simulate(SimConfig(noise_sigma=sig, rounds=250), "hidraft")
    print(f"sigma={sig:.1f} captured={v.mean_captured:.3f} length={v.mean_length:.3f} "
          f"needle={v.needle_recall:.3f} churn={v.mean_churn:.1f}")

# 6. Staleness: lag x drift (selection made during previous verify)
hdr("6. Stale selection: lag rounds x drift")
for drift in (0.0, 0.02, 0.08, 0.3):
    row = []
    for lag in (0, 1, 2, 4, 8):
        v = simulate(SimConfig(lag=lag, drift=drift, rounds=250), "hidraft")
        row.append(f"lag{lag}:{v.mean_captured:.3f}")
    print(f"drift={drift:.2f} " + " ".join(row))

# 7. Fetch overlap: page size / bandwidth vs verify time
hdr("7. Fetch overlap (churn ~10 pages/round default; verify=8ms)")
for page_mb, bw in ((0.5, 32), (2, 32), (8, 32), (8, 8), (16, 8), (32, 4)):
    c = CostModel(page_bytes_mb=page_mb, bandwidth_gb_s=bw)
    hidden = int(c.verify_ms / (c.fetch_ms(1))) if c.fetch_ms(1) else 0
    v = simulate(SimConfig(cost=c, rounds=200), "hidraft")
    print(f"page={page_mb:5.1f}MB bw={bw:2d}GB/s fetch/page={c.fetch_ms(1):.3f}ms "
          f"pages_hidden={hidden:4d} exposed/round={c.exposed_fetch(round(v.mean_churn)):.3f} "
          f"tok/time={v.tokens_per_time:.3f}")

# 8. Distant-signal fraction
hdr("8. Distant signal fraction f_distant")
for f in (0.0, 0.2, 0.4, 0.55, 0.75, 1.0):
    r = run_strategies(SimConfig(f_distant=f, rounds=250), ("sliding", "hidraft"))
    print(f"f={f:.2f} sliding_len={r['sliding'].mean_length:.3f} "
          f"hidraft_len={r['hidraft'].mean_length:.3f} "
          f"gain={r['hidraft'].tokens_per_time/r['sliding'].tokens_per_time:.2f}x")

# 9. Draft length gamma interaction + memory / concurrent requests
hdr("9. Gamma sweep and concurrent requests (capacity 65536 pages)")
for g in (2, 4, 8, 16, 32):
    r = run_strategies(SimConfig(gamma=g, rounds=200), ("sliding", "hidraft", "full"))
    print(f"gamma={g:2d} sliding={r['sliding'].mean_length:.3f} hidraft={r['hidraft'].mean_length:.3f} "
          f"full={r['full'].mean_length:.3f}")
c = CostModel()
for b, label in ((0, "sliding"), (32, "hidraft B=32"), (1024, "full/GPU-resident sel.")):
    print(f"{label:24s} resident={c.resident_pages(b):5d} "
          f"requests={concurrent_requests(c, b, 1024, 65536):8.1f}")
print(f"hidraft/full requests ratio: "
      f"{concurrent_requests(c,32,1024,65536)/concurrent_requests(c,1024,1024,65536):.1f}x "
      f"(paper: 2.2x vs GPU-resident selection -> their resident gap is far smaller)")

# 10. Inverting paper numbers
hdr("10. Inverting headline numbers")
# DFlash2 speedup 2.82 -> 4.04 (+43.3%): if round time unchanged, length +43.3%
for gamma in (8, 16):
    a0 = implied_alpha_from_length(4.0, gamma)
    a1 = implied_alpha_from_length(4.0 * 4.04 / 2.82, gamma)
    print(f"gamma={gamma}: length 4.00->{4.0*4.04/2.82:.2f} implies alpha {a0:.3f}->{a1:.3f}")
# 43% length fall: alpha_full 0.85 gamma 8
lf = accepted_length(0.85, 8)
print(f"alpha_full=0.85 gamma=8 length={lf:.3f}; -43% -> {lf*0.57:.3f} "
      f"implies sliding alpha={implied_alpha_from_length(lf*0.57, 8):.3f}")
# 2.2x requests: resident ratio
print("2.2x requests => GPU-resident selection keeps 2.2x the pages of hidraft "
      "(e.g. window+budget 64 vs 141 pages), far from full 1056 in this model")
# DSpark +45% decode at 256K for full-attention drafter: draft-time share
print("DSpark +45%: if length unchanged, round time must fall 31%; with verify "
      "fixed that needs draft+fetch to have been >=31% of round time")
