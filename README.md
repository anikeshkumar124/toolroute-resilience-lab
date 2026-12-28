# ToolRoute Resilience Lab

**A reproducible benchmark for constrained AI-agent tool routing under changing tool reliability.**

Tool-using assistants need to balance reliability, latency, cost, and access scope. This project isolates that decision layer with a controlled, synthetic benchmark. It compares static routing, adaptive Bayesian-style evidence, and an information-advantaged oracle across stationary, abrupt-disruption, and recurring-disruption scenarios.

> Independent, AI-assisted research software prototype. No actual LLM, commercial API, credentials, private data, or external service is used. Results describe only this simulation.

![Measured utility comparison](results/utility-comparison.svg)

## Research question

Under fixed budget, deadline, and authorization constraints, does discounted evidence about observed tool outcomes improve routing utility when reliability shifts? What trade-off appears in stationary conditions and when fallback retries are forbidden?

## Architecture

```mermaid
flowchart LR
  A[Seeded request generator] --> B[Shared immutable trace]
  B --> C[Policy: request metadata only]
  C --> D[Enumerate feasible tool sequences]
  D --> E[Validate scope, budget and deadline]
  E --> F[Simulated execution and early stop]
  F --> G[Observed outcomes only]
  G --> C
  F --> H[Seed-level metrics and paired analysis]
```

| Component | Responsibility |
|---|---|
| `toolroute/model.py` | Synthetic tool catalog, deterministic shared traces, legal plans, fail-closed executor |
| `toolroute/policies.py` | Six comparison policies, expected-utility optimization, discounted beta evidence |
| `toolroute/benchmark.py` | Experimental runner, metrics, per-seed aggregation and paired bootstrap |
| `tests/test_lab.py` | Constraint, correctness, reproducibility, policy and statistics tests |
| `scripts/render_report.py` | Regenerate the figure from machine-readable results |

## Experimental protocol

- Seven simulated tools; three task types (retrieve, compute, transform). Each tool has a declared task capability, authorization status, fixed integer cost and bounded random latency.
- Restricted requests can use approved tools only. The policy enumerates ordered sequences of at most three distinct tools. Worst-case cumulative latency and cost must fit the request's deadline and budget. Invalid plans are rejected **before execution**.
- All policies receive the same seeded sequence of requests and the same pre-generated potential outcomes for each tool. Only attempted outcomes are available to the adaptive policy. Non-oracle policies never receive the disruption label.
- The executor stops on the first success. Unattempted tools incur no cost or latency. Requests with no feasible plan abstain.
- Stationary reliability uses the initial probability vector throughout. Abrupt disruption changes it at the halfway point. Recurring disruption changes it during the middle third and then restores initial probabilities. Every probability is a synthetic assumption declared in source and exported in the full report.
- 12 distinct seeds (101–112), 450 requests per seed per scenario. Paired comparisons use seed-level differences, not individual requests as independent replicates.
- Utility is success (0 or 1) minus 0.16 × actual cost / request budget minus 0.12 × actual latency / deadline. We also report success, mean cost, mean latency, p95 latency, restricted-request success, abstention and rejected plans. Latency includes abstentions (zero). P95 is calculated per seed, then averaged across seeds.

### Policies

| Policy | Decision rule |
|---|---|
| Cheapest | Greedy eligible tools ordered by cost, then latency |
| Random | Random sequential extensions of a feasible sequence |
| Static prior | Exact enumeration maximizing expected utility using initial success probabilities |
| Adaptive | Same optimization, with discounted beta-evidence estimates and bounded optimism |
| Adaptive, no forgetting | Same adaptive estimator with decay = 1 (ablation) |
| Oracle | Same optimization with phase-specific probabilities; no realized outcome access |

For a sequence of tools with independent estimated success probabilities pᵢ, the probability of reaching position i is the product of previous failure probabilities. The planner optimizes the resulting expected success minus the expected normalized resource penalties, including the empty plan.

The adaptive prior has concentration 5, evidence decays by 0.97 per request, and the planner adds 0.7 posterior standard deviations to the success estimate (clipped at 1). Feedback updates only attempted tools. This is a heuristic inspired by nonstationary bandit research, not an implementation of a published regret-optimal algorithm.

## Reproduce

Requires Python 3.10+; runtime has no third-party dependencies. From the repository root:

```bash
python -m unittest discover -s tests -v
python -m toolroute.benchmark
python scripts/render_report.py
```

The benchmark writes the complete configuration and metrics to `results/benchmark.json`, a seed-level CSV, and a summary JSON. The full JSON is generated locally; the compact summary and CSV are committed.

Reproduce the one-attempt sensitivity experiment:

```bash
python -m toolroute.benchmark --scenarios abrupt --max-attempts 1 --output results/one-attempt
```

## Observed results

Measured by running the commands above on Python 3.12. Six policies × three scenarios × 12 seeds × 450 requests = **97,200 policy-request decisions** (paired across policies). Eleven automated tests passed locally.

### Utility (mean across seeds)

| Policy | Stationary | Abrupt | Recurring |
|---|---:|---:|---:|
| Cheapest | 0.752 | 0.602 | 0.655 |
| Random | 0.681 | 0.602 | 0.635 |
| Static prior | 0.751 | 0.609 | 0.661 |
| Adaptive | 0.747 | **0.641** | **0.677** |
| Adaptive, no forgetting | 0.748 | 0.634 | 0.661 |
| Oracle | 0.751 | 0.665 | 0.700 |

Adaptive is compared with the static prior planner using the same objective and enumeration algorithm. In the abrupt scenario, overall success was **74.3% versus 70.7%** and utility improved by 0.032 (paired 95% descriptive bootstrap interval [0.0261, 0.0367]). In the recurring scenario, utility improved by 0.016 [0.0120, 0.0202]. In stationary conditions it declined by 0.005 [−0.0064, −0.0036], showing that adaptation and optimism carry a cost when the prior is already accurate.

During abrupt disruption specifically, success increased from 57.9% to 65.7%. In the one-attempt sensitivity run, overall abrupt-shift success was 70.2% for adaptive versus 59.9% for static. The sensitivity run is separate; it does not imply a universally superior policy.

All evaluated policies produced zero rejected plans in the default and one-attempt runs. The unit tests separately probe invalid and unauthorized plans. This is evidence for the implemented simulator constraints, **not a security guarantee for real agents or tools**.

### Results and reproducibility artifacts

- [Default aggregate summary](results/summary.json)
- [Default per-seed results](results/per_seed.csv)
- [One-attempt sensitivity summary](results/one-attempt/summary.json)
- [One-attempt per-seed results](results/one-attempt/per_seed.csv)
- [Plot regeneration script](scripts/render_report.py)

Bootstrap intervals use 2,000 resamples of paired differences across the 12 independent seeds. They are descriptive simulation uncertainty estimates, not hypothesis-test p-values.

## Limitations and next research steps

- Synthetic independent tool outcomes and fixed declared capabilities; correlated failures, semantic errors, malicious responses, API queues and multi-stage workflows are not modeled.
- The initial prior matches the simulator's initial reliability. Adaptation helps in designed disruptions, not necessarily in deployments with different prior quality.
- Hyperparameters and change times are explicit modeling choices. No parameter search on held-out production datasets was performed.
- Exact enumeration is practical for the small catalog and maximum three attempts; larger systems need more efficient constrained planning.
- The phase-aware oracle is an information-advantaged diagnostic comparator, not a realized-outcome oracle or a universally attainable upper bound.
- The recurring scenario's normal-period summaries combine pre- and post-disruption requests; they do not estimate recovery time.
- Future evaluation should use measured tool telemetry, held-out task families, correlated outages and calibration checks before deployment claims.

## Related literature

- Schick et al. (2023), [Toolformer: Language Models Can Teach Themselves to Use Tools](https://proceedings.neurips.cc/paper_files/paper/2023/hash/d842425e4bf79ba039352da0f658a906-Abstract-Conference.html). Motivation for tool selection; this benchmark does not train or evaluate Toolformer.
- Garivier & Moulines, [On Upper-Confidence Bound Policies for Non-Stationary Bandit Problems](https://arxiv.org/abs/0805.3415). Motivation for discounting stale feedback; our finite sequence planner is distinct from their analyzed algorithms.

## Repository status

Research prototype for evaluation and extension. No paper acceptance, production performance, or percentile ranking is claimed.
