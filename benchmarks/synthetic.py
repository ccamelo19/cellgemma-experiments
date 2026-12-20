"""Deterministic two-population exchange fixture in dimensionless time."""

from dataclasses import dataclass, replace
from math import exp, isfinite


@dataclass(frozen=True)
class State:
    a: float
    b: float
    dt: float
    a_from_b: float = 1.0
    b_from_a: float = 1.0
    step: int = 0

    def __post_init__(self):
        if not all(map(isfinite, (self.a, self.b, self.dt, self.a_from_b, self.b_from_a))):
            raise ValueError("State and parameters must be finite")
        if self.dt <= 0 or min(self.a_from_b, self.b_from_a) < 0:
            raise ValueError("Expected a positive time step and nonnegative rates")
        if type(self.step) is not int or self.step < 0:
            raise ValueError("Expected a nonnegative integer step")

    @property
    def time(self):
        return self.step * self.dt


def trajectory(initial, steps):
    """Yield the checkpoint and each subsequent simultaneous Euler update."""
    if type(steps) is not int or steps < 0:
        raise ValueError("Expected a nonnegative integer step count")
    if initial.dt * (initial.a_from_b + initial.b_from_a) > 1:
        raise ValueError("Reduce dt to avoid reversing the sign of the gap")
    state = initial
    yield state
    for _ in range(steps):
        gap = state.b - state.a
        state = replace(state, step=state.step + 1,
                        a=state.a + state.dt * state.a_from_b * gap,
                        b=state.b - state.dt * state.b_from_a * gap)
        yield state


def exact(initial, elapsed):
    """Solve the exponentially decaying gap and conserved weighted sum."""
    rate = initial.a_from_b + initial.b_from_a
    if rate == 0:
        return initial.a, initial.b
    center = (initial.b_from_a * initial.a + initial.a_from_b * initial.b) / rate
    gap = (initial.b - initial.a) * exp(-rate * elapsed)
    return center - initial.a_from_b * gap / rate, center + initial.b_from_a * gap / rate


if __name__ == "__main__":
    print("steps,dt,max_absolute_error")
    for count in (8, 16, 32, 64, 128):
        start = State(0.0, 1.0, 1 / count)
        end = list(trajectory(start, count))[-1]
        a, b = exact(start, 1)
        print(f"{count},{start.dt},{max(abs(end.a - a), abs(end.b - b)):.10f}")
