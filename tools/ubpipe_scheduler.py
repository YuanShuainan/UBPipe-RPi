#!/usr/bin/env python3
"""Real-profile UBPipe scheduler for a two-node ONNX pipeline.

The scheduler joins three measurements:
1. Stage 0 latency and memory measured on node 0.
2. Stage 1 latency and memory measured on node 1.
3. Hidden-state transfer cost measured over the actual network.

It can use exact Pareto enumeration (recommended for a small number of split
points) or a discrete NSGA-II search compatible with the UBPipe methodology.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


@dataclass(frozen=True)
class Candidate:
    split_layer: int
    microbatch_size: int
    stage0_model_name: str
    stage1_model_name: str
    stage0_ms: float
    stage1_ms: float
    network_ms: float
    downstream_ms: float
    cycle_ms: float
    first_result_ms: float
    predicted_throughput: float
    node0_peak_rss_mib: float
    node1_peak_rss_mib: float
    node0_memory_ratio: float
    node1_memory_ratio: float
    max_memory_ratio: float
    balance_ratio: float
    jitter_ratio: float
    hidden_transfer_bytes: int
    feasible: bool
    violation: float
    recommended_max_inflight: int
    score: float = 0.0
    pareto_rank: int = -1


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def indexed_records(profile: dict) -> Dict[Tuple[int, int], dict]:
    result = {}
    for record in profile.get("records", []):
        key = (int(record["split_layer"]), int(record["microbatch_size"]))
        result[key] = record
    return result


def indexed_network(profile: dict) -> Dict[int, dict]:
    return {
        int(record["microbatch_size"]): record
        for record in profile.get("records", [])
    }


def stat_value(record: dict, group: str, stat: str) -> float:
    return float(record[group][stat])


def derive_memory_budget(profile: dict, explicit: float, fraction: float) -> float:
    if explicit > 0:
        return explicit
    totals = [
        float(record.get("system_memory_total_mib", 0.0))
        for record in profile.get("records", [])
        if float(record.get("system_memory_total_mib", 0.0)) > 0
    ]
    if not totals:
        raise ValueError(
            "Could not derive a memory budget. Pass an explicit --node*-memory-budget-mib."
        )
    return min(totals) * fraction


def dominates(a: Candidate, b: Candidate) -> bool:
    """Constrained Pareto dominance for minimization objectives."""
    if a.feasible and not b.feasible:
        return True
    if not a.feasible and b.feasible:
        return False
    if not a.feasible and not b.feasible:
        return a.violation < b.violation

    objectives_a = (
        a.cycle_ms,
        a.first_result_ms,
        a.max_memory_ratio,
        a.balance_ratio,
        a.jitter_ratio,
    )
    objectives_b = (
        b.cycle_ms,
        b.first_result_ms,
        b.max_memory_ratio,
        b.balance_ratio,
        b.jitter_ratio,
    )
    no_worse = all(x <= y for x, y in zip(objectives_a, objectives_b))
    strictly_better = any(x < y for x, y in zip(objectives_a, objectives_b))
    return no_worse and strictly_better


def non_dominated_sort(candidates: Sequence[Candidate]) -> List[List[int]]:
    dominates_set: List[List[int]] = [[] for _ in candidates]
    domination_count = [0 for _ in candidates]
    fronts: List[List[int]] = [[]]

    for i, candidate_i in enumerate(candidates):
        for j, candidate_j in enumerate(candidates):
            if i == j:
                continue
            if dominates(candidate_i, candidate_j):
                dominates_set[i].append(j)
            elif dominates(candidate_j, candidate_i):
                domination_count[i] += 1
        if domination_count[i] == 0:
            fronts[0].append(i)

    front_index = 0
    while front_index < len(fronts) and fronts[front_index]:
        next_front = []
        for i in fronts[front_index]:
            for j in dominates_set[i]:
                domination_count[j] -= 1
                if domination_count[j] == 0:
                    next_front.append(j)
        if next_front:
            fronts.append(next_front)
        front_index += 1
    return fronts


def crowding_distance(front: Sequence[int], candidates: Sequence[Candidate]) -> Dict[int, float]:
    distance = {index: 0.0 for index in front}
    if len(front) <= 2:
        return {index: math.inf for index in front}

    getters = [
        lambda c: c.cycle_ms,
        lambda c: c.first_result_ms,
        lambda c: c.max_memory_ratio,
        lambda c: c.balance_ratio,
        lambda c: c.jitter_ratio,
    ]
    for getter in getters:
        ordered = sorted(front, key=lambda index: getter(candidates[index]))
        distance[ordered[0]] = math.inf
        distance[ordered[-1]] = math.inf
        low = getter(candidates[ordered[0]])
        high = getter(candidates[ordered[-1]])
        if high <= low:
            continue
        for position in range(1, len(ordered) - 1):
            previous_value = getter(candidates[ordered[position - 1]])
            next_value = getter(candidates[ordered[position + 1]])
            distance[ordered[position]] += (next_value - previous_value) / (high - low)
    return distance


class UBPipeNSGA2Scheduler:
    """Discrete NSGA-II over already-profiled deployment candidates."""

    def __init__(
        self,
        population_size: int = 40,
        generations: int = 60,
        mutation_probability: float = 0.20,
        seed: int = 42,
    ) -> None:
        self.population_size = max(4, population_size)
        self.generations = max(1, generations)
        self.mutation_probability = min(max(mutation_probability, 0.0), 1.0)
        self.random = random.Random(seed)

    def _tournament(
        self,
        population: Sequence[int],
        candidates: Sequence[Candidate],
    ) -> int:
        a, b = self.random.sample(list(population), 2)
        if dominates(candidates[a], candidates[b]):
            return a
        if dominates(candidates[b], candidates[a]):
            return b
        return self.random.choice([a, b])

    def search(self, candidates: Sequence[Candidate]) -> List[int]:
        if not candidates:
            return []
        indices = list(range(len(candidates)))
        population = [self.random.choice(indices) for _ in range(self.population_size)]

        for _ in range(self.generations):
            offspring = []
            while len(offspring) < self.population_size:
                child = self._tournament(population, candidates)
                if self.random.random() < self.mutation_probability:
                    child = self.random.choice(indices)
                offspring.append(child)

            combined = population + offspring
            unique = list(dict.fromkeys(combined))
            fronts = non_dominated_sort([candidates[index] for index in unique])
            next_population: List[int] = []
            for local_front in fronts:
                actual_front = [unique[local_index] for local_index in local_front]
                if len(next_population) + len(actual_front) <= self.population_size:
                    next_population.extend(actual_front)
                    continue
                distances = crowding_distance(actual_front, candidates)
                actual_front.sort(key=lambda index: distances[index], reverse=True)
                needed = self.population_size - len(next_population)
                next_population.extend(actual_front[:needed])
                break

            while len(next_population) < self.population_size:
                next_population.append(self.random.choice(indices))
            population = next_population

        unique_population = list(dict.fromkeys(population))
        local_fronts = non_dominated_sort([candidates[index] for index in unique_population])
        return [unique_population[index] for index in local_fronts[0]]


def normalize(values: Sequence[float], value: float, higher_is_better: bool) -> float:
    low = min(values)
    high = max(values)
    if high <= low:
        return 1.0
    normalized = (value - low) / (high - low)
    return normalized if higher_is_better else 1.0 - normalized


def add_scores(
    candidates: Sequence[Candidate],
    throughput_weight: float,
    latency_weight: float,
    memory_weight: float,
    balance_weight: float,
    jitter_weight: float,
) -> List[Candidate]:
    feasible = [candidate for candidate in candidates if candidate.feasible]
    reference = feasible if feasible else list(candidates)
    throughputs = [candidate.predicted_throughput for candidate in reference]
    latencies = [candidate.first_result_ms for candidate in reference]
    memories = [candidate.max_memory_ratio for candidate in reference]
    balances = [candidate.balance_ratio for candidate in reference]
    jitters = [candidate.jitter_ratio for candidate in reference]

    fronts = non_dominated_sort(candidates)
    rank_by_index = {
        index: rank for rank, front in enumerate(fronts) for index in front
    }

    output = []
    for index, candidate in enumerate(candidates):
        if candidate.feasible:
            score = (
                throughput_weight
                * normalize(throughputs, candidate.predicted_throughput, True)
                + latency_weight
                * normalize(latencies, candidate.first_result_ms, False)
                + memory_weight
                * normalize(memories, candidate.max_memory_ratio, False)
                + balance_weight
                * normalize(balances, candidate.balance_ratio, False)
                + jitter_weight
                * normalize(jitters, candidate.jitter_ratio, False)
            )
        else:
            score = -candidate.violation
        output.append(
            Candidate(
                **{
                    **asdict(candidate),
                    "score": score,
                    "pareto_rank": rank_by_index[index],
                }
            )
        )
    return output


def build_candidates(args: argparse.Namespace) -> tuple[List[Candidate], float, float]:
    stage0_profile = load_json(args.stage0_profile)
    stage1_profile = load_json(args.stage1_profile)
    network_profile = load_json(args.network_profile)

    stage0 = indexed_records(stage0_profile)
    stage1 = indexed_records(stage1_profile)
    network = indexed_network(network_profile)

    node0_budget = derive_memory_budget(
        stage0_profile,
        args.node0_memory_budget_mib,
        args.memory_budget_fraction,
    )
    node1_budget = derive_memory_budget(
        stage1_profile,
        args.node1_memory_budget_mib,
        args.memory_budget_fraction,
    )

    common_keys = sorted(set(stage0) & set(stage1))
    candidates: List[Candidate] = []
    for split_layer, microbatch_size in common_keys:
        if microbatch_size not in network:
            print(
                f"Skipping split={split_layer}, microbatch={microbatch_size}: "
                "no matching network profile.",
                flush=True,
            )
            continue

        record0 = stage0[(split_layer, microbatch_size)]
        record1 = stage1[(split_layer, microbatch_size)]
        net = network[microbatch_size]

        stage0_ms = stat_value(record0, "latency_ms", args.latency_stat)
        stage1_ms = stat_value(record1, "latency_ms", args.latency_stat)
        network_ms = stat_value(net, "round_trip_ms", args.network_stat)
        downstream_ms = stage1_ms + network_ms
        cycle_ms = max(stage0_ms, downstream_ms)
        first_result_ms = stage0_ms + downstream_ms
        throughput = microbatch_size * 1000.0 / cycle_ms

        rss0 = float(record0["peak_rss_mib"])
        rss1 = float(record1["peak_rss_mib"])
        ratio0 = rss0 / node0_budget
        ratio1 = rss1 / node1_budget
        max_ratio = max(ratio0, ratio1)
        feasible = ratio0 <= 1.0 and ratio1 <= 1.0
        violation = max(0.0, ratio0 - 1.0) + max(0.0, ratio1 - 1.0)
        balance_ratio = abs(stage0_ms - downstream_ms) / cycle_ms

        stage0_mean = float(record0["latency_ms"]["mean"])
        stage1_mean = float(record1["latency_ms"]["mean"])
        stage0_p95 = float(record0["latency_ms"]["p95"])
        stage1_p95 = float(record1["latency_ms"]["p95"])
        network_mean = float(net["round_trip_ms"]["mean"])
        network_p95 = float(net["round_trip_ms"]["p95"])
        mean_cycle = max(stage0_mean, stage1_mean + network_mean)
        p95_cycle = max(stage0_p95, stage1_p95 + network_p95)
        jitter_ratio = max(0.0, p95_cycle / mean_cycle - 1.0)

        pipeline_occupancy = math.ceil(first_result_ms / cycle_ms)
        recommended_inflight = max(
            2,
            min(
                args.max_inflight_limit,
                pipeline_occupancy + args.inflight_margin,
            ),
        )

        candidates.append(
            Candidate(
                split_layer=split_layer,
                microbatch_size=microbatch_size,
                stage0_model_name=str(record0["model_name"]),
                stage1_model_name=str(record1["model_name"]),
                stage0_ms=stage0_ms,
                stage1_ms=stage1_ms,
                network_ms=network_ms,
                downstream_ms=downstream_ms,
                cycle_ms=cycle_ms,
                first_result_ms=first_result_ms,
                predicted_throughput=throughput,
                node0_peak_rss_mib=rss0,
                node1_peak_rss_mib=rss1,
                node0_memory_ratio=ratio0,
                node1_memory_ratio=ratio1,
                max_memory_ratio=max_ratio,
                balance_ratio=balance_ratio,
                jitter_ratio=jitter_ratio,
                hidden_transfer_bytes=int(net["payload_bytes"]),
                feasible=feasible,
                violation=violation,
                recommended_max_inflight=recommended_inflight,
            )
        )

    if not candidates:
        raise RuntimeError("No matching Stage0/Stage1/network profile combinations were found.")
    return candidates, node0_budget, node1_budget



def select_throughput_first(
    candidates: Sequence[Candidate],
    indices: Sequence[int],
    throughput_tolerance: float,
) -> int:
    """Select a high-throughput candidate, then prefer a balanced deployment.

    Candidates within ``throughput_tolerance`` of the best prediction are
    treated as equivalent. This prevents tiny profiling noise from overriding
    stage balance, latency and memory headroom.
    """
    if not indices:
        raise ValueError("No candidate indices were supplied.")
    if not 0 < throughput_tolerance <= 1.0:
        raise ValueError("throughput_tolerance must be in (0, 1].")
    best_throughput = max(candidates[index].predicted_throughput for index in indices)
    threshold = best_throughput * throughput_tolerance
    near_optimal = [
        index for index in indices
        if candidates[index].predicted_throughput >= threshold
    ]
    return min(
        near_optimal,
        key=lambda index: (
            candidates[index].balance_ratio,
            candidates[index].first_result_ms,
            candidates[index].max_memory_ratio,
            candidates[index].jitter_ratio,
            candidates[index].cycle_ms,
        ),
    )

def write_csv(path: Path, candidates: Sequence[Candidate]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [asdict(candidate) for candidate in candidates]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_table(candidates: Sequence[Candidate]) -> None:
    print("\nCandidate deployments")
    print(
        "split  mb  stage0   stage1   net    cycle   throughput  RSS0   RSS1   "
        "balance  feasible  rank  score"
    )
    for candidate in sorted(candidates, key=lambda item: (-item.score, item.cycle_ms)):
        print(
            f"{candidate.split_layer:>5}  {candidate.microbatch_size:>2}  "
            f"{candidate.stage0_ms:>7.1f}  {candidate.stage1_ms:>7.1f}  "
            f"{candidate.network_ms:>5.1f}  {candidate.cycle_ms:>7.1f}  "
            f"{candidate.predicted_throughput:>10.3f}  "
            f"{candidate.node0_peak_rss_mib:>5.0f}  "
            f"{candidate.node1_peak_rss_mib:>5.0f}  "
            f"{candidate.balance_ratio:>7.3f}  "
            f"{str(candidate.feasible):>8}  "
            f"{candidate.pareto_rank:>4}  {candidate.score:>6.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage0-profile", type=Path, required=True)
    parser.add_argument("--stage1-profile", type=Path, required=True)
    parser.add_argument("--network-profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("selected_config.json"))
    parser.add_argument("--csv-output", type=Path, default=Path("scheduler_candidates.csv"))
    parser.add_argument("--algorithm", choices=["exact", "nsga2"], default="exact")
    parser.add_argument(
        "--selection-policy",
        choices=["throughput", "weighted"],
        default="throughput",
        help="Use throughput-first selection by default; weighted preserves the original score rule.",
    )
    parser.add_argument(
        "--throughput-tolerance",
        type=float,
        default=0.99,
        help="Treat candidates within this ratio of best predicted throughput as equivalent.",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--latency-stat", choices=["mean", "median", "p95"], default="mean")
    parser.add_argument("--network-stat", choices=["mean", "median", "p95"], default="median")
    parser.add_argument("--node0-memory-budget-mib", type=float, default=0.0)
    parser.add_argument("--node1-memory-budget-mib", type=float, default=0.0)
    parser.add_argument("--memory-budget-fraction", type=float, default=0.80)
    parser.add_argument("--max-inflight-limit", type=int, default=8)
    parser.add_argument("--inflight-margin", type=int, default=2)

    parser.add_argument("--throughput-weight", type=float, default=0.55)
    parser.add_argument("--latency-weight", type=float, default=0.10)
    parser.add_argument("--memory-weight", type=float, default=0.10)
    parser.add_argument("--balance-weight", type=float, default=0.20)
    parser.add_argument("--jitter-weight", type=float, default=0.05)

    parser.add_argument("--population-size", type=int, default=40)
    parser.add_argument("--generations", type=int, default=60)
    parser.add_argument("--mutation-probability", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not 0 < args.memory_budget_fraction <= 1.0:
        raise ValueError("memory-budget-fraction must be in (0, 1].")
    if not 0 < args.throughput_tolerance <= 1.0:
        raise ValueError("throughput-tolerance must be in (0, 1].")
    if args.top_k <= 0:
        raise ValueError("top-k must be positive.")
    weights = [
        args.throughput_weight,
        args.latency_weight,
        args.memory_weight,
        args.balance_weight,
        args.jitter_weight,
    ]
    if any(weight < 0 for weight in weights) or sum(weights) <= 0:
        raise ValueError("Scheduler weights must be non-negative and not all zero.")
    weight_sum = sum(weights)
    weights = [weight / weight_sum for weight in weights]

    raw_candidates, node0_budget, node1_budget = build_candidates(args)
    candidates = add_scores(raw_candidates, *weights)

    feasible_indices = [
        index for index, candidate in enumerate(candidates) if candidate.feasible
    ]
    if not feasible_indices:
        best = min(candidates, key=lambda item: item.violation)
        print_table(candidates)
        raise RuntimeError(
            "No candidate satisfies both memory budgets. "
            f"Smallest violation: split={best.split_layer}, mb={best.microbatch_size}, "
            f"violation={best.violation:.3f}."
        )

    if args.algorithm == "exact":
        first_front = non_dominated_sort(candidates)[0]
        eligible = [
            index for index in first_front if candidates[index].feasible
        ]
    else:
        scheduler = UBPipeNSGA2Scheduler(
            population_size=args.population_size,
            generations=args.generations,
            mutation_probability=args.mutation_probability,
            seed=args.seed,
        )
        eligible = [
            index for index in scheduler.search(candidates) if candidates[index].feasible
        ]
        if not eligible:
            eligible = feasible_indices

    if args.selection_policy == "weighted":
        selected_index = max(eligible, key=lambda index: candidates[index].score)
    else:
        selected_index = select_throughput_first(
            candidates,
            eligible,
            args.throughput_tolerance,
        )
    selected = candidates[selected_index]

    recommended_indices = sorted(
        feasible_indices,
        key=lambda index: (
            -candidates[index].predicted_throughput,
            candidates[index].balance_ratio,
            candidates[index].first_result_ms,
        ),
    )[: args.top_k]

    print_table(candidates)
    print("\nSelected deployment")
    print(f"  Algorithm: {args.algorithm}")
    print(f"  Selection policy: {args.selection_policy}")
    print(f"  Split layer: {selected.split_layer}")
    print(f"  Microbatch size: {selected.microbatch_size}")
    print(f"  Recommended max_inflight: {selected.recommended_max_inflight}")
    print(f"  Predicted throughput: {selected.predicted_throughput:.3f} samples/s")
    print(f"  Predicted first-result latency: {selected.first_result_ms:.3f} ms")
    print(f"  Stage balance ratio: {selected.balance_ratio:.3f}")
    print(f"  Node0 RSS/budget: {selected.node0_peak_rss_mib:.1f}/{node0_budget:.1f} MiB")
    print(f"  Node1 RSS/budget: {selected.node1_peak_rss_mib:.1f}/{node1_budget:.1f} MiB")

    result = {
        "schema_version": 2,
        "scheduler": "UBPipe real-profile multi-objective scheduler",
        "algorithm": args.algorithm,
        "selection_policy": args.selection_policy,
        "throughput_tolerance": args.throughput_tolerance,
        "selected": asdict(selected),
        "recommended_candidates": [
            asdict(candidates[index]) for index in recommended_indices
        ],
        "memory_budgets_mib": {
            "node0": node0_budget,
            "node1": node1_budget,
        },
        "objective_weights": {
            "throughput": weights[0],
            "first_result_latency": weights[1],
            "memory": weights[2],
            "stage_balance": weights[3],
            "jitter": weights[4],
        },
        "profile_inputs": {
            "stage0": str(args.stage0_profile),
            "stage1": str(args.stage1_profile),
            "network": str(args.network_profile),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_csv(args.csv_output, candidates)
    print(f"Selected configuration written to {args.output}")
    print(f"All candidate metrics written to {args.csv_output}")


if __name__ == "__main__":
    main()
