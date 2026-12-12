import numpy as np
from pathlib import Path

from navsim.agents.diffusiondrive.constraint_aware.kinematic_constraints import calculate_kinematic_penalty
from navsim.agents.diffusiondrive.constraint_aware.safety_constraints import calculate_collision_penalty


folder = Path("experiments/project_evaluation")

results = {
    "baseline": [],
    "kinematic": [],
    "safety": [],
    "combined": [],
    "feasibility": [],
}

for file in sorted(folder.glob("*.npz")):
    data = np.load(file)
    candidates = data["candidates"]
    scores = data["scores"]
    gt = data["ground_truth"]
    obstacles = np.load(folder / f"{file.stem}_obstacles.npy")

    kin = np.array([
        calculate_kinematic_penalty(t) for t in candidates
    ])

    safety = np.array([
        calculate_collision_penalty(t, obstacles) for t in candidates
    ])

    baseline = int(np.argmax(scores))

    selected = {
        "baseline": baseline,
        "kinematic": int(np.argmax(scores - kin)),
        "safety": int(np.argmax(scores - safety)),
        "combined": int(np.argmax(scores - kin - safety)),
    }

    # select the highest-confidence candidate with no violations
    feasible = np.where((kin < 1e-8) & (safety < 1e-8))[0]

    if len(feasible) > 0:
        selected["feasibility"] = int(
            feasible[np.argmax(scores[feasible])]
        )
    else:
        # use the lowest-penalty candidate when none are feasible
        selected["feasibility"] = int(
            np.argmax(scores - 10 * kin - 10 * safety)
        )

    for method, index in selected.items():
        trajectory = candidates[index]
        errors = np.linalg.norm(
            trajectory[:, :2] - gt[:, :2], axis=1
        )

        results[method].append({
            "changed": int(index != baseline),
            "ade": float(errors.mean()),
            "fde": float(errors[-1]),
            "kin": float(kin[index]),
            "safety": float(safety[index]),
        })


print("\nmethod         changed   ade     fde     kin      safety")

for method, rows in results.items():
    print(
        f"{method:<14} "
        f"{sum(r['changed'] for r in rows):>2}/20   "
        f"{np.mean([r['ade'] for r in rows]):>6.3f}  "
        f"{np.mean([r['fde'] for r in rows]):>6.3f}  "
        f"{np.mean([r['kin'] for r in rows]):>7.3f}  "
        f"{np.mean([r['safety'] for r in rows]):>8.3f}"
    )
