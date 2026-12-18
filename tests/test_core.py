import math
import unittest

from hidraft_lab.core import (
    CostModel, SimConfig, acceptance, accepted_length, captured_mass,
    concurrent_requests, greedy_verify, implied_alpha_from_length,
    run_strategies, simulate, top_b, zipf_weights,
)


class TestProfiles(unittest.TestCase):
    def test_zipf_normalised_descending(self):
        w = zipf_weights(100, 1.1)
        self.assertAlmostEqual(sum(w), 1.0)
        self.assertTrue(all(w[i] >= w[i + 1] for i in range(99)))

    def test_zipf_s0_uniform(self):
        w = zipf_weights(50, 0.0)
        self.assertTrue(all(abs(x - 0.02) < 1e-12 for x in w))

    def test_captured_bounds(self):
        w = zipf_weights(64, 1.0)
        self.assertEqual(captured_mass(w, set()), 0.0)
        self.assertAlmostEqual(captured_mass(w, set(range(64))), 1.0)

    def test_top_b(self):
        self.assertEqual(top_b([0.1, 0.5, 0.3], 2), {1, 2})
        self.assertEqual(top_b([0.1, 0.5], 0), set())


class TestAcceptance(unittest.TestCase):
    def test_full_capture_is_alpha_full(self):
        self.assertAlmostEqual(acceptance(0.85, 0.35, 0.55, 1.0), 0.85)

    def test_no_capture_penalty(self):
        self.assertAlmostEqual(acceptance(0.85, 0.35, 0.55, 0.0),
                               0.85 - 0.35 * 0.55)

    def test_no_distant_signal_no_penalty(self):
        self.assertAlmostEqual(acceptance(0.85, 0.35, 0.0, 0.0), 0.85)

    def test_accepted_length_formula(self):
        self.assertAlmostEqual(accepted_length(0.0, 8), 1.0)   # bonus only
        self.assertAlmostEqual(accepted_length(1.0, 8), 9.0)
        a = 0.7
        expect = sum(a ** i for i in range(9))
        self.assertAlmostEqual(accepted_length(a, 8), expect)

    def test_implied_alpha_inverts_length(self):
        for a in (0.3, 0.65, 0.85):
            self.assertAlmostEqual(
                implied_alpha_from_length(accepted_length(a, 8), 8), a, places=5)


class TestLossless(unittest.TestCase):
    def test_output_always_target_prefix(self):
        target = [5, 3, 9, 1, 7, 7, 2]
        for draft in ([5, 3, 9, 1], [5, 3, 0, 0], [0], [], [5, 3, 9, 1, 7, 7, 2]):
            out = greedy_verify(list(draft), target)
            self.assertEqual(out, target[:len(out)])
            self.assertGreaterEqual(len(out), 1)


class TestCosts(unittest.TestCase):
    def test_fetch_hidden_below_threshold(self):
        c = CostModel()  # 2MB/page, 32GB/s, verify 8ms -> 128 pages hidden
        self.assertEqual(c.exposed_fetch(10), 0.0)
        self.assertEqual(c.exposed_fetch(128), 0.0)
        self.assertGreater(c.exposed_fetch(256), 0.0)

    def test_exposed_fetch_linear_beyond(self):
        c = CostModel()
        e1, e2 = c.exposed_fetch(256), c.exposed_fetch(384)
        self.assertAlmostEqual(e2 - e1, c.fetch_ms(128) / c.verify_ms)

    def test_concurrent_requests_inverse_memory(self):
        c = CostModel(window_pages=32)
        cap = 64 * 1024
        r_small = concurrent_requests(c, 32, 1024, cap)
        r_full = concurrent_requests(c, 1024, 1024, cap)
        self.assertAlmostEqual(r_small / r_full, (32 + 1024) / (32 + 32))


class TestSimulation(unittest.TestCase):
    def setUp(self):
        self.cfg = SimConfig(rounds=200)

    def test_budget_zero_equals_sliding(self):
        cfg = SimConfig(rounds=100, budget=0)
        self.assertAlmostEqual(simulate(cfg, "hidraft").mean_length,
                               simulate(cfg, "sliding").mean_length)

    def test_budget_all_equals_full_capture(self):
        cfg = SimConfig(rounds=50, n_pages=64, budget=64)
        self.assertAlmostEqual(simulate(cfg, "oracle").mean_captured, 1.0)

    def test_strategy_ordering(self):
        res = run_strategies(self.cfg)
        self.assertGreaterEqual(res["oracle"].mean_captured + 1e-9,
                                res["hidraft"].mean_captured)
        self.assertGreater(res["hidraft"].mean_captured,
                           res["random"].mean_captured)
        self.assertGreater(res["hidraft"].mean_length,
                           res["sliding"].mean_length)
        self.assertGreater(res["full"].mean_length, res["hidraft"].mean_length)

    def test_hidraft_faster_than_sliding_and_full(self):
        res = run_strategies(self.cfg)
        self.assertGreater(res["hidraft"].tokens_per_time,
                           res["sliding"].tokens_per_time)
        self.assertGreater(res["hidraft"].tokens_per_time,
                           res["full"].tokens_per_time)

    def test_deterministic(self):
        a = simulate(self.cfg, "hidraft")
        b = simulate(self.cfg, "hidraft")
        self.assertEqual(a, b)

    def test_more_budget_more_capture(self):
        caps = [simulate(SimConfig(rounds=150, budget=b), "hidraft").mean_captured
                for b in (4, 16, 64, 256)]
        self.assertTrue(all(caps[i] < caps[i + 1] for i in range(3)))

    def test_noise_hurts_capture(self):
        lo = simulate(SimConfig(rounds=200, noise_sigma=0.1), "hidraft")
        hi = simulate(SimConfig(rounds=200, noise_sigma=2.0), "hidraft")
        self.assertGreater(lo.mean_captured, hi.mean_captured)


if __name__ == "__main__":
    unittest.main()
