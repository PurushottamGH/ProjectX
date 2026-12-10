"""One native search allowance shared by nested legacy execution boundaries."""
from contextlib import contextmanager
from contextvars import ContextVar
import math
import time


_CURRENT = ContextVar('xaip_search_budget', default=None)


class SearchBudget:
    """Charge actual work before it executes and retain the first exhaustion."""
    def __init__(self, *, max_candidates=64, max_steps=100000, timeout_seconds=5.0):
        if (type(max_candidates) is not int or not 1 <= max_candidates <= 64
                or type(max_steps) is not int or not 1 <= max_steps <= 100000
                or type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds)
                or not 0 < timeout_seconds <= 5.0):
            raise ValueError('invalid positive shared search limits')
        self.max_candidates, self.max_steps = max_candidates, max_steps
        self.steps = self.units = self.candidates = 0
        self.exhausted = False
        self.exhaustion = None
        self.started = time.perf_counter()
        self.deadline = self.started + timeout_seconds

    def _stop(self, reason):
        self.exhausted = True
        self.exhaustion = self.exhaustion or reason
        raise RuntimeError('shared search exceeded ' + self.exhaustion + ' budget')

    def charge(self, steps=0, units=0):
        if self.exhausted:
            self._stop(self.exhaustion)
        if time.perf_counter() >= self.deadline:
            self._stop('time')
        if self.steps + steps > self.max_steps:
            self._stop('steps')
        if self.units + units > 1000000:
            self._stop('units')
        self.steps += steps
        self.units += units

    def candidate(self):
        self.charge()
        if self.candidates >= self.max_candidates:
            self._stop('candidates')
        self.candidates += 1

    def resources(self):
        return {'guest_steps': self.steps, 'candidates': self.candidates,
                'elapsed_seconds': time.perf_counter() - self.started}


def current_budget():
    return _CURRENT.get()


def reserve_candidate():
    budget = current_budget()
    if budget is not None:
        budget.candidate()


@contextmanager
def search_scope(budget):
    """Nested consumers inherit the active allowance; finally always resets it."""
    active = current_budget()
    token = _CURRENT.set(active if active is not None else budget)
    try:
        yield current_budget()
    finally:
        _CURRENT.reset(token)
