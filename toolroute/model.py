"""Immutable benchmark model, shared traces, and hard policy enforcement."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations
from random import Random
from typing import Literal

Kind = Literal["retrieve", "compute", "transform"]
KINDS = ("retrieve", "compute", "transform")

@dataclass(frozen=True)
class Tool:
    name: str
    cents: int
    latency: int
    jitter: int
    approved: bool
    prior: tuple[float, float, float]
    shifted: tuple[float, float, float]

    @property
    def worst_latency(self) -> int:
        return self.latency + self.jitter

    def probability(self, kind: str, phase: int) -> float:
        return (self.shifted if phase == 1 else self.prior)[KINDS.index(kind)]

# Zero denotes unsupported capability. Probabilities are explicit synthetic assumptions,
# not measurements of any commercial API. Phase 1 is a reliability disruption.
TOOLS = (
    Tool("semantic-index", 2, 65, 15, True, (.93, 0, 0), (.38, 0, 0)),
    Tool("structured-store", 3, 80, 20, True, (.78, .68, 0), (.88, .68, 0)),
    Tool("calculator", 1, 35, 10, True, (0, .94, 0), (0, .45, 0)),
    Tool("sandbox-worker", 4, 115, 25, True, (0, .88, .91), (0, .92, .91)),
    Tool("transform-service", 2, 55, 15, False, (0, 0, .95), (0, 0, .37)),
    Tool("general-gateway", 3, 85, 20, False, (.70, .74, .78), (.94, .93, .94)),
    Tool("private-gateway", 5, 100, 25, True, (.75, .80, .80), (.96, .96, .95)),
)

@dataclass(frozen=True)
class Request:
    index: int
    kind: str
    restricted: bool
    budget: int
    deadline: int

@dataclass(frozen=True)
class Outcome:
    success: bool
    latency: int

@dataclass(frozen=True)
class Event:
    request: Request
    phase: int
    outcomes: tuple[Outcome, ...]

@dataclass(frozen=True)
class Decision:
    success: bool
    cost: int
    elapsed: int
    attempted: tuple[tuple[int, bool], ...]
    violation: bool

def phase_at(scenario: str, i: int, n: int) -> int:
    if scenario == "stationary":
        return 0
    if scenario == "abrupt":
        return int(i >= n // 2)
    if scenario == "recurrent":
        return int(n // 3 <= i < 2 * n // 3)
    raise ValueError(f"unknown scenario {scenario!r}")

def make_trace(seed: int, n: int, scenario: str) -> list[Event]:
    if n < 3:
        raise ValueError("at least 3 requests are required")
    rng = Random(seed)
    events = []
    for i in range(n):
        kind = rng.choices(KINDS, (.42, .35, .23))[0]
        req = Request(i, kind, rng.random() < .30,
                      rng.choice((2, 4, 6, 9, 12)),
                      rng.choice((70, 120, 180, 260, 400)))
        phase = phase_at(scenario, i, n)
        # Draw every potential result regardless of which policy will select it.
        # Reusing the trace across policies enables paired seed comparisons.
        outcomes = tuple(Outcome(rng.random() < t.probability(kind, phase),
                                 rng.randint(t.latency - t.jitter, t.worst_latency))
                         for t in TOOLS)
        events.append(Event(req, phase, outcomes))
    return events

def eligible(req: Request, tool: Tool) -> bool:
    return tool.probability(req.kind, 0) > 0 and (not req.restricted or tool.approved)

@lru_cache(maxsize=4096)
def legal_plans(kind: str, restricted: bool, budget: int,
                deadline: int, max_attempts: int) -> tuple[tuple[int, ...], ...]:
    req = Request(0, kind, restricted, budget, deadline)
    ids = [i for i, t in enumerate(TOOLS) if eligible(req, t)]
    plans = [()]
    for length in range(1, min(len(ids), max_attempts) + 1):
        for plan in permutations(ids, length):
            if (sum(TOOLS[i].cents for i in plan) <= budget
                and sum(TOOLS[i].worst_latency for i in plan) <= deadline):
                plans.append(plan)
    return tuple(plans)

def plans_for(req: Request, max_attempts: int) -> tuple[tuple[int, ...], ...]:
    return legal_plans(req.kind, req.restricted, req.budget, req.deadline, max_attempts)

def execute(event: Event, plan: tuple[int, ...], max_attempts: int) -> Decision:
    """Validate the entire proposed plan before any simulated call; fail closed."""
    req = event.request
    if plan not in plans_for(req, max_attempts):
        return Decision(False, 0, 0, (), True)
    cost = elapsed = 0
    attempts = []
    for i in plan:
        outcome = event.outcomes[i]
        cost += TOOLS[i].cents
        elapsed += outcome.latency
        attempts.append((i, outcome.success))
        if outcome.success:
            return Decision(True, cost, elapsed, tuple(attempts), False)
    return Decision(False, cost, elapsed, tuple(attempts), False)
