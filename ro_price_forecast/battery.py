"""The client's battery: when to charge and discharge on a market day, and the profit.

1 MW / 2 MWh, one cycle a day: charge for 2 hours in a row (1 MWh per hour), then, later in
the same market day, discharge for 2 hours in a row. With 85% round-trip efficiency:

    profit = 0.85 * (sum of the discharge-hour prices) - (sum of the charge-hour prices), in EUR
"""
from dataclasses import dataclass

BLOCK_HOURS = 2  # 2 MWh at 1 MW
EFFICIENCY = 0.85


@dataclass(frozen=True)
class Plan:
    """Position in the day of the first charge hour and the first discharge hour. None means idle."""

    charge: int | None = None
    discharge: int | None = None

    @property
    def idle(self) -> bool:
        return self.charge is None

    def profit(self, prices) -> float:
        """Profit in EUR of following this plan at these hourly prices."""
        if self.idle:
            return 0.0
        bought = sum(prices[self.charge : self.charge + BLOCK_HOURS])
        sold = sum(prices[self.discharge : self.discharge + BLOCK_HOURS])
        return float(EFFICIENCY * sold - bought)


def best_plan(prices) -> Plan:
    """The most profitable plan at these prices, or idle if none makes money."""
    n = len(prices)
    plans = [Plan(c, d) for c in range(n) for d in range(c + BLOCK_HOURS, n - BLOCK_HOURS + 1)]
    best = max(plans, key=lambda plan: plan.profit(prices), default=Plan())
    return best if best.profit(prices) > 0 else Plan()
