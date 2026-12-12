import numpy as np
from pathlib import Path

from navsim.agents.diffusiondrive.constraint_aware.kinematic_constraints import calculate_kinematic_penalty
from navsim.agents.diffusiondrive.constraint_aware.safety_constraints import calculate_collision_penalty


folder = Path("experiments/project_evaluation")

margins = [0.5, 1.0, 2.0, 4.0, 8.0]
results = {margin: [] for margin in margins}
baseline_results = []
feasibility_results = []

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

    def measure(index):
        errors = np.linalg.norm(
            candidates[index, :, :2] - gt[:, :2], axis=1
        )
        return [
            int(index != baseline),
            float(errors.mean()),
            float(errors[-1]),
            float(kin[index]),
            float(safety[index]),
        ]

    baseline_results.append(measure(baseline))

    feasible = np.where((kin < 1e-8) & (safety < 1e-8))[0]

    if len(feasible):
        selected = int(feasible[np.argmax(scores[feasible])])
    else:
        selected = int(np.argmax(scores - 10 * kin - 10 * safety))

    feasibility_results.append(measure(selected))

    for margin in margins:
        eligible = np.where(scores >= scores[baseline] - margin)[0]

        # choose the safest candidate within the confidence margin
        penalties = kin[eligible] + safety[eligible]
        best_penalty = penalties.min()

        tied = eligible[np.isclose(penalties, best_penalty)]
        selected = int(tied[np.argmax(scores[tied])])

        results[margin].append(measure(selected))


def summarize(name, rows):
    values = np.asarray(rows)

    print(
        f"{name:<18} "
        f"{int(values[:, 0].sum()):>3}/{len(rows):<3} "
        f"{values[:, 1].mean():>7.3f} "
        f"{values[:, 2].mean():>7.3f} "
        f"{values[:, 3].mean():>8.4f} "
        f"{values[:, 4].mean():>9.4f}"
    )


print("\nmethod             changed      ade     fde      kin     safety")

summarize("baseline", baseline_results)
summarize("feasibility", feasibility_results)

for margin in margins:
    summarize(f"margin {margin}", results[margin])
