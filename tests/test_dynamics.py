import math
import unittest

from lsp import Inputs
from lsp.dynamics import Body, DynamicsPlan, plan_dynamics
from lsp.motion import plan_waypoints


class DynamicsTests(unittest.TestCase):
    def test_si_units_sample_the_full_shared_clock_and_replay(self):
        plan = plan_dynamics(
            {
                "a": Body(
                    position=(1, 2), radius=0.25, velocity=(2, 0), gravity=(0, 4)
                ),
                "b": Body(position=(7, 2), radius=0.5),
            },
            size=(8, 5),
            frames=5,
            fps=4,
        )
        self.assertEqual(plan.contacts, ())
        self.assertEqual(plan.positions["a"][2], (2, 2.5))
        self.assertEqual(plan.positions["a"][-1], (3, 4))
        self.assertEqual(plan.positions["b"], ((7, 2),) * 5)
        for name, path in plan.paths.items():
            self.assertEqual(path[-1][0], 1)
            self.assertEqual(
                Inputs(prompt=name, target_region=(0, 0, 1, 1), path=path).path, path
            )
            keys = [(i, x, y) for i, (_, x, y) in enumerate(path)]
            self.assertEqual(plan_waypoints(keys, fps=plan.fps), path)
        saved = DynamicsPlan.model_validate_json(plan.model_dump_json())
        self.assertEqual(saved.paths, plan.paths)
        self.assertEqual(
            plan_dynamics(**saved.model_dump(exclude={"contacts", "positions"})), plan
        )

    def test_fast_discs_cannot_pass_through_each_other_between_frames(self):
        bodies = {
            "b": Body(position=(14, 3), radius=0.5, velocity=(-8, 0)),
            "a": Body(position=(4, 3), radius=0.5, velocity=(8, 0)),
        }
        for fps in (1, 16, 60):
            plan = plan_dynamics(bodies, size=(20, 10), frames=fps + 1, fps=fps)
            (hit,) = plan.contacts
            self.assertEqual((hit.first, hit.second, hit.wall), ("a", "b", None))
            self.assertAlmostEqual(hit.seconds, 9 / 16)
            self.assertAlmostEqual(hit.frame, fps * 9 / 16)
            self.assertEqual(hit.point, (9, 3))
            self.assertEqual(hit.normal, (1, 0))
            self.assertEqual(hit.before, ((8, 0), (-8, 0)))
            self.assertEqual(hit.after, ((-8, 0), (8, 0)))
            self.assertAlmostEqual(plan.positions["a"][-1][0], 5)
            self.assertAlmostEqual(plan.positions["b"][-1][0], 13)

    def test_independent_gravity_oblique_contact_and_unequal_masses(self):
        plan = plan_dynamics(
            {
                "a": Body(
                    position=(2, 2), radius=0.5, velocity=(6, 0), gravity=(0, 8), mass=2
                ),
                "b": Body(position=(6, 3), radius=0.5),
            },
            size=(12, 10),
            frames=2,
            fps=1,
            restitution=0.5,
        )
        (hit,) = plan.contacts
        self.assertAlmostEqual(hit.frame, 0.5)
        self.assertEqual(hit.point, (5.5, 3))
        self.assertEqual(hit.before, ((6, 4), (0, 0)))
        (a_x, a_y), (b_x, b_y) = hit.after
        self.assertAlmostEqual(2 * a_x + b_x, 2 * 6)
        self.assertAlmostEqual(b_x - a_x, 0.5 * 6)
        self.assertEqual((a_y, b_y), (4, 0))
        self.assertEqual(plan.positions["a"][-1], (6.5, 6))
        self.assertEqual(plan.positions["b"][-1], (9, 3))

    def test_acceleration_can_turn_separating_discs_back_into_contact(self):
        plan = plan_dynamics(
            {
                "a": Body(
                    position=(4, 2), radius=0.5, velocity=(-2, 0), gravity=(16, 0)
                ),
                "b": Body(position=(6, 2), radius=0.5),
            },
            size=(12, 4),
            frames=2,
            fps=1,
        )
        (hit,) = plan.contacts
        self.assertAlmostEqual(hit.seconds, 0.5)
        self.assertAlmostEqual(plan.positions["a"][-1][0], 5 + 0.5 * 16 * 0.5**2)
        self.assertAlmostEqual(plan.positions["b"][-1][0], 9)

    def test_damped_hops_settle_without_stopping_tangential_motion(self):
        for e in (0, 0.5):
            plan = plan_dynamics(
                {
                    "a": Body(
                        position=(2, 1), radius=0.5, velocity=(1, 0), gravity=(0, 8)
                    )
                },
                size=(10, 5.5),
                frames=9,
                fps=2,
                restitution=e,
            )
            hit = plan.contacts[0]
            self.assertEqual((hit.seconds, hit.wall, hit.second), (1, "bottom", None))
            self.assertEqual(hit.point, (3, 5.5))
            self.assertEqual(hit.after, ((1, -8 * e), (0, 0)))
            self.assertEqual(plan.positions["a"][3], (3.5, 4 if e else 5))
            self.assertAlmostEqual(plan.positions["a"][-1][0], 6)
            self.assertEqual(plan.positions["a"][-1][1], 5)

    def test_corner_and_multiple_impacts_include_both_clock_endpoints(self):
        plan = plan_dynamics(
            {"a": Body(position=(0.5, 0.5), radius=0.5, velocity=(-8, -8))},
            size=(5, 5),
            frames=2,
            fps=1,
        )
        self.assertEqual(
            [(c.seconds, c.wall) for c in plan.contacts],
            [
                (0, "left"),
                (0, "top"),
                (0.5, "right"),
                (0.5, "bottom"),
                (1, "left"),
                (1, "top"),
            ],
        )
        self.assertEqual(plan.positions["a"][-1], (0.5, 0.5))

    def test_repeated_impacts_do_not_drop_the_last_frame_contact(self):
        plan = plan_dynamics(
            {"a": Body(position=(0.5, 1), radius=0.5, velocity=(60, 0))},
            size=(2, 2),
            frames=2,
            fps=1,
        )
        self.assertEqual(len(plan.contacts), 60)
        self.assertAlmostEqual(plan.contacts[-1].seconds, 1)
        self.assertEqual(plan.contacts[-1].wall, "left")
        self.assertEqual(plan.positions["a"][-1], (0.5, 1))

    def test_three_touching_discs_transfer_momentum_at_the_same_instant(self):
        plan = plan_dynamics(
            {
                "a": Body(position=(1, 1), radius=0.5, velocity=(2, 0)),
                "b": Body(position=(2, 1), radius=0.5),
                "c": Body(position=(3, 1), radius=0.5),
            },
            size=(8, 2),
            frames=2,
            fps=1,
        )
        self.assertEqual(
            [(c.first, c.second, c.seconds) for c in plan.contacts],
            [("a", "b", 0), ("b", "c", 0)],
        )
        self.assertEqual([p[-1][0] for p in plan.positions.values()], [1, 2, 5])

    def test_grazing_motion_and_static_support_do_not_generate_impulses(self):
        plan = plan_dynamics(
            {
                "a": Body(position=(2, 2.5), radius=0.5, velocity=(4, 0)),
                "b": Body(position=(4, 3.5), radius=0.5, gravity=(0, 9.81)),
            },
            size=(8, 4),
            frames=3,
            fps=2,
        )
        self.assertEqual(plan.contacts, ())
        self.assertEqual(plan.positions["b"], ((4, 3.5),) * 3)

    def test_reject_invalid_geometry_clock_and_unsupported_stacks(self):
        a = Body(position=(2, 2), radius=0.5)
        for change in (
            {"radius": 0},
            {"radius": 1e-12},
            {"velocity": (math.inf, 0)},
            {"gravity": (0, math.nan)},
            {"mass": -1},
            {"position": (True, 0)},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                Body(**(a.model_dump() | change))
        for change in (
            {"bodies": {}},
            {"bodies": {" ": a}},
            {"size": (1, 4)},
            {"bodies": {"a": a, "b": a}},
            {"size": (2, 3)},
            {"bodies": {"a": a.model_copy(update={"radius": -2})}},
            {"restitution": 1.01},
            {"restitution": -0.1},
            {"fps": 0},
            {"frames": 125},
            {"frames": True},
            {"frames": 2.5},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                plan_dynamics(
                    **({"bodies": {"a": a}, "size": (5, 5), "frames": 5} | change)
                )
        with self.assertRaisesRegex(ValueError, "sustained"):
            plan_dynamics(
                {"a": a, "b": Body(position=(2, 1), radius=0.5, gravity=(0, 1))},
                size=(4, 4),
                frames=2,
            )
