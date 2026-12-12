import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry import Polygon

from navsim.agents.diffusiondrive.constraint_aware.kinematic_constraints import calculate_kinematic_penalty
from navsim.agents.diffusiondrive.constraint_aware.safety_constraints import calculate_collision_penalty, make_box
from navsim.agents.diffusiondrive.constraint_aware.trajectory_reranking import select_best_trajectory


folder = Path("experiments/project_evaluation")
output = folder / "final_results"
output.mkdir(exist_ok=True)

methods = ["baseline", "kinematic", "safety", "combined", "confidence"]
rows = []
changed_scenes = []

for file in sorted(folder.glob("*.npz")):
    data = np.load(file)
    candidates = data["candidates"]
    scores = data["scores"]
    gt = data["ground_truth"]
    obstacles = np.load(folder / f"{file.stem}_obstacles.npy")

    baseline = int(np.argmax(scores))

    selected = {
        "baseline": baseline,
        "kinematic": select_best_trajectory(
            candidates, scores, kinematic_weight=1.0,
            safety_weight=0.0
        ),
        "safety": select_best_trajectory(
            candidates, scores, kinematic_weight=0.0,
            safety_weight=1.0, obstacle_positions=obstacles
        ),
        "combined": select_best_trajectory(
            candidates, scores, kinematic_weight=1.0,
            safety_weight=1.0, obstacle_positions=obstacles
        ),
        "confidence": select_best_trajectory(
            candidates, scores, kinematic_weight=1.0,
            safety_weight=1.0, obstacle_positions=obstacles,
            method="confidence", confidence_margin=8.0
        ),
    }

    kin = np.array([
        calculate_kinematic_penalty(t) for t in candidates
    ])

    safety = np.array([
        calculate_collision_penalty(t, obstacles) for t in candidates
    ])

    for method, index in selected.items():
        trajectory = candidates[index]
        errors = np.linalg.norm(
            trajectory[:, :2] - gt[:, :2], axis=1
        )

        rows.append({
            "scene": file.stem,
            "method": method,
            "selected_index": index,
            "changed": int(index != baseline),
            "ade": float(errors.mean()),
            "fde": float(errors[-1]),
            "kinematic_penalty": float(kin[index]),
            "safety_penalty": float(safety[index]),
        })

    if selected["confidence"] != baseline:
        changed_scenes.append({
            "scene": file.stem,
            "baseline": candidates[baseline],
            "reranked": candidates[selected["confidence"]],
            "ground_truth": gt,
            "obstacles": obstacles,
            "candidates": candidates,
        })


with open(output / "scene_results.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)


summary = []

for method in methods:
    subset = [r for r in rows if r["method"] == method]

    summary.append({
        "method": method,
        "scenes": len(subset),
        "changed": sum(r["changed"] for r in subset),
        "ade": float(np.mean([r["ade"] for r in subset])),
        "fde": float(np.mean([r["fde"] for r in subset])),
        "kinematic_penalty": float(np.mean([
            r["kinematic_penalty"] for r in subset
        ])),
        "safety_penalty": float(np.mean([
            r["safety_penalty"] for r in subset
        ])),
    })

with open(output / "summary.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=summary[0].keys())
    writer.writeheader()
    writer.writerows(summary)


for metric, ylabel in [
    ("ade", "average displacement error (m)"),
    ("fde", "final displacement error (m)"),
    ("safety_penalty", "mean geometric safety penalty"),
    ("kinematic_penalty", "mean kinematic penalty"),
]:
    plt.figure(figsize=(9, 5))

    plt.bar(
        [r["method"] for r in summary],
        [r[metric] for r in summary]
    )

    plt.ylabel(ylabel)
    plt.title(metric.replace("_", " "))
    plt.tight_layout()
    plt.savefig(output / f"{metric}.png", dpi=200)
    plt.close()


for example in changed_scenes:
    fig, ax = plt.subplots(figsize=(9, 7))

    for trajectory in example["candidates"]:
        ax.plot(
            trajectory[:, 0], trajectory[:, 1],
            color="lightgray", alpha=0.25
        )

    for obstacle in example["obstacles"]:
        polygon = make_box(*obstacle)
        x, y = polygon.exterior.xy
        ax.fill(x, y, color="gray", alpha=0.3)

    for name, trajectory, style in [
        ("baseline", example["baseline"], "-"),
        ("confidence reranking", example["reranked"], "--"),
        ("ground truth", example["ground_truth"], ":"),
    ]:
        points = np.vstack((np.zeros(3), trajectory))

        ax.plot(
            points[:, 0], points[:, 1],
            linestyle=style, linewidth=2.5, label=name
        )

    ax.scatter(0, 0, color="black", marker="x", label="ego origin")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(example["scene"])
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        output / f"trajectory_{example['scene']}.png",
        dpi=200
    )
    plt.close(fig)


print("\nfinal evaluation\n")
print("method        changed     ade     fde      kin    safety")

for r in summary:
    print(
        f"{r['method']:<13} "
        f"{r['changed']:>3}/{r['scenes']:<3} "
        f"{r['ade']:>7.3f} "
        f"{r['fde']:>7.3f} "
        f"{r['kinematic_penalty']:>8.4f} "
        f"{r['safety_penalty']:>8.4f}"
    )

print("\nqualitative comparisons:", len(changed_scenes))
print("results saved to:", output)
