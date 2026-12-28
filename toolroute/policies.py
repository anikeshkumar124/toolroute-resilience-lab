"""Competing routing baselines and discounted beta-evidence adaptation."""
from dataclasses import dataclass
from math import sqrt
from random import Random
from .model import KINDS, TOOLS, Request, Decision, plans_for

@dataclass(frozen=True)
class Objective:
    cost_weight: float = .16
    latency_weight: float = .12
    max_attempts: int = 3

    def __post_init__(self):
        if not (0 <= self.cost_weight <= 1 and 0 <= self.latency_weight <= 1):
            raise ValueError("penalties must lie in [0, 1]")
        if not 1 <= self.max_attempts <= 3:
            raise ValueError("max_attempts must lie in 1..3")

def expected_utility(plan: tuple[int, ...], p: tuple[float, ...],
                     req: Request, obj: Objective) -> float:
    """Early-stop expected utility under independent Bernoulli outcomes.

    Reservation uses worst-case latency, but expected utility uses mean latency.
    """
    survive = 1.0
    exp_cost = exp_latency = 0.0
    for i in plan:
        exp_cost += survive * TOOLS[i].cents
        exp_latency += survive * TOOLS[i].latency
        survive *= 1.0 - p[i]
    return (1.0 - survive - obj.cost_weight * exp_cost / req.budget
            - obj.latency_weight * exp_latency / req.deadline)

def choose_best(req: Request, obj: Objective, p: tuple[float, ...]) -> tuple[int, ...]:
    # Deterministic ordering resolves equal scores consistently.
    return max(plans_for(req, obj.max_attempts),
               key=lambda plan: (expected_utility(plan, p, req, obj), -len(plan),
                                 tuple(-i for i in plan)))

class Policy:
    def __init__(self, obj: Objective):
        self.obj = obj

    def choose(self, req: Request, phase: int = 0) -> tuple[int, ...]:
        raise NotImplementedError

    def observe(self, req: Request, decision: Decision) -> None:
        pass

class Cheapest(Policy):
    def choose(self, req, phase=0):
        legal = plans_for(req, self.obj.max_attempts)
        selected = ()
        for i in sorted(range(len(TOOLS)), key=lambda j: (TOOLS[j].cents, TOOLS[j].latency, j)):
            candidate = selected + (i,)
            if candidate in legal:
                selected = candidate
        return selected

class RandomFeasible(Policy):
    def __init__(self, obj, seed):
        super().__init__(obj)
        self.rng = Random(seed)

    def choose(self, req, phase=0):
        legal = plans_for(req, self.obj.max_attempts)
        # Sequentially sample an eligible extension, not an arbitrary invalid plan.
        selected = ()
        while True:
            extensions = [p for p in legal if len(p) == len(selected) + 1
                          and p[:-1] == selected]
            if not extensions:
                return selected
            selected = self.rng.choice(extensions)

class PriorPlanner(Policy):
    def choose(self, req, phase=0):
        return choose_best(req, self.obj,
                           tuple(t.probability(req.kind, 0) for t in TOOLS))

class OraclePlanner(Policy):
    """Diagnostic comparator with phase-level probabilities; no realized outcomes."""
    def choose(self, req, phase=0):
        return choose_best(req, self.obj,
                           tuple(t.probability(req.kind, phase) for t in TOOLS))

class AdaptivePlanner(Policy):
    """Discounted beta evidence + optional exploration bonus.

    This is a heuristic inspired by nonstationary bandits, not a reproduction of
    discounted UCB or a claim of its regret guarantees. Priors are synthetic.
    """
    def __init__(self, obj, decay=.97, prior_strength=5.0, optimism=.7):
        super().__init__(obj)
        if not 0 < decay <= 1 or prior_strength <= 0 or optimism < 0:
            raise ValueError("invalid adaptive hyperparameters")
        self.decay = decay
        self.prior_strength = prior_strength
        self.optimism = optimism
        self.evidence = {}  # (kind, tool) -> successes, failures, last index

    def get_evidence(self, kind, i, now):
        s, f, then = self.evidence.get((kind, i), (0.0, 0.0, now))
        if now < then:
            raise ValueError("requests must be processed chronologically")
        weight = self.decay ** (now - then)
        return s * weight, f * weight

    def estimate(self, req, i):
        p = TOOLS[i].probability(req.kind, 0)
        if p == 0:
            return 0.0
        s, f = self.get_evidence(req.kind, i, req.index)
        alpha, beta = p * self.prior_strength + s, (1 - p) * self.prior_strength + f
        mean = alpha / (alpha + beta)
        variance = alpha * beta / ((alpha + beta)**2 * (alpha + beta + 1))
        return min(1.0, mean + self.optimism * sqrt(variance))

    def choose(self, req, phase=0):
        return choose_best(req, self.obj, tuple(self.estimate(req, i) for i in range(len(TOOLS))))

    def observe(self, req, decision):
        for i, ok in decision.attempted:
            s, f = self.get_evidence(req.kind, i, req.index)
            self.evidence[req.kind, i] = (s + int(ok), f + int(not ok), req.index)

def make_policies(obj: Objective, seed: int, decay: float = .97):
    return {
        "cheapest": Cheapest(obj),
        "random": RandomFeasible(obj, seed + 991_991),
        "static-prior": PriorPlanner(obj),
        "adaptive": AdaptivePlanner(obj, decay=decay),
        "adaptive-no-forgetting": AdaptivePlanner(obj, decay=1.0),
        "oracle": OraclePlanner(obj),
    }
