"""Economic accounting for compute allocation and goal episodes.
Failure cost is configurable; default accounting preserves rev3 behavior.
Abstaining pays only the compute already spent deciding.
"""
import math
R_SUCCESS = 1.0
C_FAIL = 0.5
C_EXPANSION = 0.001
C_STEP = 0.01
BUDGETS = {"fixed_low": 10, "fixed_mid": 40, "fixed_high": 1000}


def validate_failure_cost(value: float) -> float:
    """Return a finite, nonnegative failure cost or reject invalid configuration."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("c_fail must be a number")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("c_fail must be finite and nonnegative")
    return value


def utility(success: bool, attempted: bool, expansions: int, steps: int, *, c_fail: float = C_FAIL) -> float:
    c_fail = validate_failure_cost(c_fail)
    return (R_SUCCESS * float(success) - c_fail * float(attempted and not success)
            - C_EXPANSION * expansions - C_STEP * steps)
