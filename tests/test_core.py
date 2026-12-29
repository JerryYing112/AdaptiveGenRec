import math
import unittest
from collections import Counter
from types import SimpleNamespace

import numpy as np

from adaptivegenrec.budget import select, summary, interval
from adaptivegenrec.dataset import Interaction, count_training_popularity
from adaptivegenrec.evaluation import novelty_queries
from adaptivegenrec.ranker import swappable, plan, apply_plan, fold, Offer
from adaptivegenrec.recall import (
    build_prefix_index,
    semantic_candidates,
    reciprocal_rank_fusion,
)
from adaptivegenrec.replay import expand
from adaptivegenrec.routing import cross_fit, relative_gate
from adaptivegenrec.sid_decoding import SidTrie, collect_predictions


class RetrievalTests(unittest.TestCase):
    def test_overlap_counts_each_user_once(self):
        train = [
            Interaction("u", (1,), 2),
            Interaction("u", (1, 2), 3),
            Interaction("v", (1,), 2),
        ]
        self.assertEqual(count_training_popularity(train), Counter({1: 2, 2: 2, 3: 1}))

    def test_seen_target_filter_retains_cold(self):
        rows = [Interaction("a", (1,), 1), Interaction("b", (2,), 99)]
        self.assertEqual(novelty_queries(rows, 100, top_k=50), rows[1:])

    def test_prefix_excludes_seen_and_prefers_deeper(self):
        codes = {1: (1, 2, 3), 2: (1, 3, 4), 3: (1, 2, 5)}
        idx = build_prefix_index(codes, [2, 1, 3])
        self.assertEqual(semantic_candidates([1], codes, idx, 2, {1}), [3, 2])

    def test_rrf_rewards_agreement(self):
        self.assertEqual(
            reciprocal_rank_fusion([1, 2], [3, 2], 10, 0.5, {1: 0, 2: 1, 3: 2}),
            [2, 1, 3],
        )

    def test_sids_are_not_unique(self):
        trie = SidTrie.build({1: (3, 4, 0), 2: (3, 4, 0)}, {1: 2, 2: 4})
        self.assertEqual(
            collect_predictions([[3, 4, 0], [3, 4, 0], [7, 0]], trie, 0, 2),
            ([(3, 4, 0)], [2], 1),
        )

    def test_collision_mass_renormalized_after_filtering(self):
        codes = {i: (i,) for i in range(32)}
        groups = {p: [i] for i, p in codes.items()}
        groups[(0,)] = [0, 32, 33]
        pop = Counter({i: 1 for i in range(34)})
        pop[32] = 3
        beam = dict(items=list(codes), logp=[-4.0] * 32)
        ids, mass = expand(beam, codes, groups, [0], pop)
        self.assertNotIn(0, mass)
        self.assertEqual(len(set(ids)), 20)
        self.assertAlmostEqual(math.exp(mass[32] - mass[33]), 3)
        self.assertAlmostEqual(math.exp(mass[32]) + math.exp(mass[33]), math.exp(-4))


class RoutingTests(unittest.TestCase):
    def test_slots(self):
        base = list(range(20))
        pop = Counter({i: 10 for i in base})
        pop[11] = 1
        slots, incoming = swappable(base, [18, 22], pop)
        self.assertEqual(set(slots), set(range(10, 20)) - {11, 18})
        self.assertEqual(incoming, [22])

    def test_optimal_prefix(self):
        o = SimpleNamespace(slots=[19, 12], incoming=[21, 22])
        pairs, n = plan(o, [0.1, 0.5, 0.5, 0.9], True)
        self.assertEqual(n, 1)
        self.assertEqual(apply_plan(list(range(20)), pairs, n), list(range(19)) + [22])
        self.assertEqual(plan(o, [0.9, 0.9, 0.8, 0.8], True)[1], 0)

    def test_budget_per_fold_with_ties(self):
        mask, rate = select([2, 2, 0, 4, 9], [0, 0, 0, 1, 1], 0.5)
        self.assertEqual(mask.tolist(), [True, True, False, False, True])
        np.testing.assert_allclose(rate, [2 / 3] * 3 + [0.5] * 2)
        with self.assertRaises(ValueError):
            select([np.nan], [0], 0.5)

    def test_matched_random_and_decomposition(self):
        r = summary(
            [4, 3, 2, 1], [0] * 4, [1, 0, 1, 0], [1, 1, 0, 0], [0, 0, 1, 0], 0.5
        )
        self.assertEqual((r["hits"], r["random_hits"]), (3, 1.5))
        self.assertEqual((r["retained_net_vs_hot"], r["recovered_net_vs_hot"]), (1, 1))
        self.assertEqual(interval([0.0, 0.0], ["a", "b"], draws=30), [0.0, 0.0])

    def test_outer_fold_targets_do_not_affect_own_predictions(self):
        folds = np.repeat(np.arange(5), 4)
        x = np.arange(40).reshape(20, 2)
        offers = [
            Offer(list(range(20)), [19], [21], np.array([[0.0], [1.0]]), 0.0, 0.0)
            for _ in folds
        ]
        y = np.array([21, 21, 19, 0] * 5)

        def fit(targets):
            models, d = cross_fit(x, offers, targets, folds)
            gate, _ = relative_gate(x, folds, d, d * 0)
            return models[0]["ranker"], gate[folds == 0]

        a, u = fit(y)
        y[folds == 0] = 19
        b, v = fit(y)
        self.assertEqual(a, b)
        np.testing.assert_allclose(u, v)
        self.assertIn(fold("user"), range(5))


if __name__ == "__main__":
    unittest.main()
