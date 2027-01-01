import unittest
from importlib.util import find_spec

if find_spec("torch"):
    import torch

    from lsp.regions import release_map, time_ramp


@unittest.skipUnless(find_spec("torch"), "requires torch")
class RegionTests(unittest.TestCase):
    def setUp(self):
        self.labels = torch.zeros(5, 32, 64, dtype=torch.uint8)
        self.names = {"sky": 0, "stone": 1, "ring": 2}
        self.base = {"region": "all", "noise": 1}

    def test_order_touching_and_patch_expansion(self):
        self.labels[:, :, :16] = 1
        self.labels[:, :, 32:50] = 2
        rules = [
            self.base,
            {"region": ["stone", "ring"], "noise": 0.5},
            {"region": "stone", "cover": 0.5, "noise": 0},
            {"region": ["stone", "ring"], "touching": "sky", "noise": 0.25},
        ]
        levels = release_map(self.labels, self.names, rules)
        torch.testing.assert_close(
            levels, torch.tensor([0.25, 0.25, 0.5, 0.5]).expand(2, 2, 4)
        )
        torch.testing.assert_close(
            release_map(self.labels, self.names, rules[:3]),
            torch.full_like(levels, 0.5),
        )

    def test_coverage_in_causal_windows(self):
        labels = torch.zeros(22, 32, 32, dtype=torch.uint8)
        labels[[0, 1, 5, 6, 17, 18]] = 1
        rules = [self.base, {"region": "stone", "cover": 0.25, "noise": 0}]
        actual = release_map(labels, self.names, rules)
        torch.testing.assert_close(
            actual[:, 0, 0], torch.tensor([0.0, 1, 0, 1, 1, 0, 1])
        )

    def test_ramp_in_pixel_time(self):
        change = {"frame": 1, "ramp": 4, "before": 0}
        levels = torch.ones(37, 2, 4, dtype=torch.float64)
        actual = time_ramp(levels, change)
        expected = levels.float()
        expected[0] = 0
        expected[1] = 0.375
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            release_map(self.labels, self.names, [self.base], change), expected[:2]
        )
        actual = time_ramp(levels, {"frame": 120})
        torch.testing.assert_close(actual[-1], torch.full((2, 4), 0.405))

    def test_growth_and_small_islands(self):
        self.labels[0, :, 30:32] = 1
        self.labels[1:, :, 31] = 1
        rules = [self.base, {"region": "stone", "grow": 3, "noise": 0}]
        actual = release_map(self.labels, self.names, rules)
        torch.testing.assert_close(
            actual[:, 0, :], torch.tensor([[0.0] * 4, [1.0] * 4])
        )

    @unittest.skipUnless(find_spec("PIL"), "requires Pillow")
    def test_hull_fills_gap(self):
        self.labels[:, :, [0, 63]] = 2
        rule = {"region": "ring", "noise": 0, "cover": 0.99}
        self.assertTrue(
            (release_map(self.labels, self.names, [self.base, rule]) == 1).all()
        )
        self.assertTrue(
            (
                release_map(self.labels, self.names, [self.base, dict(rule, hull=True)])
                == 0
            ).all()
        )

    def test_invalid_inputs(self):
        for labels in [self.labels.float(), self.labels[:2], self.labels[:, :, :31]]:
            with self.assertRaises(ValueError):
                release_map(labels, self.names, [self.base])
        for names in [{"a": 1, "b": 1}, {"all": 1}, {"a": 256}, {"a": False}]:
            with self.assertRaises(ValueError):
                release_map(self.labels, names, [self.base])
        rule = {"region": "ring", "noise": 0}
        for rules in [[], [rule], [dict(self.base, grow=1)]] + [
            [self.base, rule | override]
            for override in [
                {"region": "missing"},
                {"region": []},
                {"noise": float("nan")},
                {"cover": float("inf")},
                {"grow": -1},
                {"hull": 1},
                {"touching": "missing"},
                {"typo": 0},
            ]
        ]:
            with self.assertRaises(ValueError):
                release_map(self.labels, self.names, rules)
        for change in [
            {},
            {"frame": 5},
            {"frame": 1, "ramp": 0},
            {"frame": 1, "before": float("nan")},
            {"frame": 1, "unknown": 0},
        ]:
            with self.assertRaises(ValueError):
                release_map(self.labels, self.names, [self.base], change)
