import json
import unittest
from dataclasses import asdict

from synthetic import State, exact, trajectory


class ExchangeTests(unittest.TestCase):
    def test_disabled(self):
        for state in trajectory(State(2, 5, 0.1, 0, 0), 30):
            self.assertEqual((state.a, state.b), (2, 5))

    def test_each_direction(self):
        for forward, reverse in ((1, 0), (0, 1), (1, 1)):
            end = list(trajectory(State(0, 1, 0.25, forward, reverse), 1))[-1]
            self.assertEqual((end.a, end.b), (0.25 * forward, 1 - 0.25 * reverse))

    def test_swap(self):
        first = trajectory(State(2, 5, 0.1, 1, 2), 30)
        swapped = trajectory(State(5, 2, 0.1, 2, 1), 30)
        for left, right in zip(first, swapped, strict=True):
            self.assertEqual((left.a, left.b), (right.b, right.a))
            self.assertAlmostEqual(2 * left.a + left.b, 9)

    def test_json_restart(self):
        states = list(trajectory(State(3, 1, 0.01, 2, 1), 100))
        restored = State(**json.loads(json.dumps(asdict(states[37]))))
        self.assertEqual(list(trajectory(restored, 63)), states[37:])
        self.assertEqual(states[-1].time, 1)

    def test_first_order_convergence(self):
        errors = []
        for count in (32, 64, 128):
            initial = State(0, 1, 1 / count, 2, 1)
            end = list(trajectory(initial, count))[-1]
            a, b = exact(initial, 1)
            errors.append(max(abs(end.a - a), abs(end.b - b)))
        for coarse, fine in zip(errors, errors[1:]):
            self.assertAlmostEqual(coarse / fine, 2, delta=0.1)

    def test_invalid_steps(self):
        for dt in (0, -1, float("nan"), 0.6):
            with self.assertRaises(ValueError):
                list(trajectory(State(0, 1, dt), 1))
