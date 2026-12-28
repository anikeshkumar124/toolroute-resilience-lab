"""Run paired seeded experiments, summarize with seed-level bootstrap intervals."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
from random import Random
from statistics import mean, stdev
from math import ceil
from .model import TOOLS, make_trace, execute
from .policies import Objective, make_policies

METRICS = ("success", "mean_cost", "mean_latency", "p95_latency", "utility",
           "restricted_success", "abstention", "violations")

def metrics(rows, obj):
    if not rows:
        raise ValueError("empty metric group")
    d = [decision for _, decision in rows]
    restricted = [decision.success for req, decision in rows if req.restricted]
    return {
        "success": mean(x.success for x in d),
        "mean_cost": mean(x.cost for x in d),
        "mean_latency": mean(x.elapsed for x in d),
        "p95_latency": sorted(x.elapsed for x in d)[ceil(.95 * len(d)) - 1],
        "utility": mean(int(x.success) - obj.cost_weight*x.cost/req.budget
                        - obj.latency_weight*x.elapsed/req.deadline for req, x in rows),
        "restricted_success": mean(restricted) if restricted else None,
        "abstention": mean(not x.attempted and not x.violation for x in d),
        "violations": sum(x.violation for x in d),
    }

def run_seed(seed, n, scenario, obj, decay=.97):
    trace = make_trace(seed, n, scenario)
    result = []
    for name, policy in make_policies(obj, seed, decay).items():
        overall = []
        by_phase = {}
        # Oracle alone receives actual phase. Other planners never see drift label.
        for event in trace:
            req = event.request
            plan = policy.choose(req, event.phase if name == "oracle" else 0)
            decision = execute(event, plan, obj.max_attempts)
            policy.observe(req, decision)
            overall.append((req, decision))
            by_phase.setdefault(event.phase, []).append((req, decision))
        result.append({"scenario": scenario, "seed": seed, "policy": name,
                       "period": "overall", **metrics(overall, obj)})
        for phase, rows in sorted(by_phase.items()):
            result.append({"scenario": scenario, "seed": seed, "policy": name,
                           "period": ("disrupted" if phase == 1 else "normal"),
                           **metrics(rows, obj)})
    return result

def bootstrap_interval(differences, draws=2000, seed=845720):
    """Paired bootstrap of independent seed-level effect sizes, not individual requests."""
    rng = Random(seed)
    n = len(differences)
    if n < 2:
        raise ValueError("need at least two independent seeds")
    samples = sorted(mean(rng.choice(differences) for _ in range(n)) for _ in range(draws))
    return [samples[int(.025 * draws)], samples[ceil(.975 * draws)-1]]

def aggregate(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault((row["scenario"], row["period"], row["policy"]), []).append(row)
    result = []
    for (scenario, period, name), group in sorted(grouped.items()):
        out = {"scenario": scenario, "period": period, "policy": name, "seeds": len(group)}
        for m in METRICS:
            v = [x[m] for x in group if x[m] is not None]
            out[m] = mean(v) if v else None
            out[m + "_sd"] = stdev(v) if len(v) > 1 else None
        if name != "static-prior":
            baselines = {r["seed"]: r for r in grouped[scenario, period, "static-prior"]}
            delta = [r["utility"] - baselines[r["seed"]]["utility"] for r in group]
            out["paired_utility_delta"] = mean(delta)
            out["paired_utility_95pct_bootstrap"] = bootstrap_interval(delta)
        result.append(out)
    return result

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(101, 113)))
    p.add_argument("--requests", type=int, default=450)
    p.add_argument("--scenarios", nargs="+", choices=["stationary", "abrupt", "recurrent"],
                   default=["stationary", "abrupt", "recurrent"])
    p.add_argument("--decay", type=float, default=.97)
    p.add_argument("--cost-weight", type=float, default=.16)
    p.add_argument("--latency-weight", type=float, default=.12)
    p.add_argument("--max-attempts", type=int, default=3)
    p.add_argument("--output", type=Path, default=Path("results"))
    args = p.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds) or len(args.seeds) < 2:
        p.error("provide at least two distinct seeds")
    if len(set(args.scenarios)) != len(args.scenarios):
        p.error("scenarios must be distinct")
    obj = Objective(args.cost_weight, args.latency_weight, args.max_attempts)
    rows = []
    for scenario in args.scenarios:
        for seed in args.seeds:
            rows.extend(run_seed(seed, args.requests, scenario, obj, args.decay))
    if any(r["violations"] for r in rows):
        raise RuntimeError("policy produced an invalid plan")
    summary = aggregate(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"configuration": {"seeds": args.seeds, "requests_per_seed": args.requests,
                                "scenarios": args.scenarios, "decay": args.decay,
                                "objective": asdict(obj),
                                "tools": [asdict(t) for t in TOOLS]},
              "summary": summary, "per_seed": rows}
    (args.output/"benchmark.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    with (args.output/"per_seed.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    # Compact machine-readable summary for quick comparison.
    (args.output/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print("scenario    policy                    success     utility   cost  p95ms")
    for r in summary:
        if r["period"] == "overall":
            print(f'{r["scenario"]:11} {r["policy"]:25} {r["success"]:.3f}      {r["utility"]:.3f}    {r["mean_cost"]:.2f}  {r["p95_latency"]:.1f}')
    print(f"Saved {len(rows)} seed-period-policy summaries. Zero rejected plans.")

if __name__ == "__main__":
    main()
