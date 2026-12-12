import csv
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from navsim.agents.diffusiondrive.constraint_aware.kinematic_constraints import calculate_kinematic_penalty
from navsim.agents.diffusiondrive.constraint_aware.safety_constraints import calculate_collision_penalty


folder = Path("experiments/project_evaluation")
output = folder / "results"
output.mkdir(exist_ok=True)

methods = {
    "baseline": (0.0, 0.0),
    "kinematic": (1.0, 0.0),
    "safety": (0.0, 1.0),
    "combined": (1.0, 1.0),
}

rows = []
examples = []

for file in sorted(folder.glob("*.npz")):
    data = np.load(file)
    candidates = data["candidates"]
    scores = data["scores"]
    ground_truth = data["ground_truth"]
    obstacles = np.load(folder / f"{file.stem}_obstacles.npy")

    start = time.perf_counter()

    kin = np.array([
        calculate_kinematic_penalty(t) for t in candidates
    ])

    safety = np.array([
        calculate_collision_penalty(t, obstacles) for t in candidates
    ])

    penalty_time = time.perf_counter() - start
    baseline_index = int(np.argmax(scores))

    for method, (kin_weight, safety_weight) in methods.items():
        start = time.perf_counter()

        final_scores = scores - kin_weight * kin - safety_weight * safety
        index = int(np.argmax(final_scores))

        selection_time = time.perf_counter() - start
        trajectory = candidates[index]

        distances = np.linalg.norm(
            trajectory[:, :2] - ground_truth[:, :2], axis=1
        )

        rows.append({
            "scene": file.stem,
            "method": method,
            "selected_index": index,
            "changed": int(index != baseline_index),
            "ade": float(np.mean(distances)),
            "fde": float(distances[-1]),
            "kinematic_penalty": float(kin[index]),
            "safety_penalty": float(safety[index]),
            "selection_seconds": selection_time,
            "penalty_seconds": penalty_time,
        })

    examples.append({
        "scene": file.stem,
        "candidates": candidates,
        "scores": scores,
        "ground_truth": ground_truth,
        "obstacles": obstacles,
        "kin": kin,
        "safety": safety,
    })


# save individual scene results
with open(output / "scene_results.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)


# calculate summary
summary = []

for method in methods:
    subset = [row for row in rows if row["method"] == method]

    summary.append({
        "method": method,
        "scenes": len(subset),
        "changed": sum(row["changed"] for row in subset),
        "ade": np.mean([row["ade"] for row in subset]),
        "fde": np.mean([row["fde"] for row in subset]),
        "kinematic_penalty": np.mean([
            row["kinematic_penalty"] for row in subset
        ]),
        "safety_penalty": np.mean([
            row["safety_penalty"] for row in subset
        ]),
    })

with open(output / "summary.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=summary[0].keys())
    writer.writeheader()
    writer.writerows(summary)


# plot quantitative comparisons
labels = [item["method"] for item in summary]

for metric, ylabel in [
    ("ade", "average displacement error (m)"),
    ("fde", "final displacement error (m)"),
    ("kinematic_penalty", "mean kinematic penalty"),
    ("safety_penalty", "mean safety penalty"),
]:
    values = [item[metric] for item in summary]

    plt.figure(figsize=(8, 5))
    plt.bar(labels, values)
    plt.ylabel(ylabel)
    plt.title(metric.replace("_", " ").title())
    plt.tight_layout()
    plt.savefig(output / f"{metric}.png", dpi=200)
    plt.close()


# plot one scene with the highest baseline safety penalty
example = max(
    examples,
    key=lambda item: item["safety"][int(np.argmax(item["scores"]))]
)

candidates = example["candidates"]
scores = example["scores"]
kin = example["kin"]
safety = example["safety"]

plt.figure(figsize=(9, 7))

for trajectory in candidates:
    plt.plot(
        trajectory[:, 0], trajectory[:, 1],
        color="lightgray", alpha=0.35
    )

baseline = candidates[np.argmax(scores)]
combined = candidates[np.argmax(scores - kin - safety)]
ground_truth = example["ground_truth"]

plt.plot(
    baseline[:, 0], baseline[:, 1],
    label="baseline", linewidth=2.5
)

plt.plot(
    combined[:, 0], combined[:, 1],
    label="combined", linewidth=2.5, linestyle="--"
)

plt.plot(
    ground_truth[:, 0], ground_truth[:, 1],
    label="ground truth", linewidth=2.5
)

plt.scatter([0], [0], marker="x", color="black", label="ego origin")

plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.title(f"trajectory comparison: {example['scene']}")
plt.axis("equal")
plt.legend()
plt.tight_layout()
plt.savefig(output / "trajectory_comparison.png", dpi=200)
plt.close()


print("\nfour-way evaluation complete\n")

for item in summary:
    print(
        f"{item['method']:>10} | "
        f"changed: {item['changed']:>2}/20 | "
        f"ade: {item['ade']:.3f} | "
        f"fde: {item['fde']:.3f} | "
        f"kin: {item['kinematic_penalty']:.4f} | "
        f"safety: {item['safety_penalty']:.4f}"
    )

print("\nresults saved to:", output)
