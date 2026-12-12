import numpy as np
from pathlib import Path

from navsim.agents.diffusiondrive.constraint_aware.kinematic_constraints import calculate_kinematic_penalty
from navsim.agents.diffusiondrive.constraint_aware.safety_constraints import calculate_collision_penalty


folder = Path("experiments/project_evaluation")
weights = [0, 1, 5, 10, 25, 50, 100]

scenes = []

for file in sorted(folder.glob("*.npz")):
    data = np.load(file)
    candidates = data["candidates"]
    scores = data["scores"]
    obstacles = np.load(folder / f"{file.stem}_obstacles.npy")

    kin = np.array([
        calculate_kinematic_penalty(t) for t in candidates
    ])

    safety = np.array([
        calculate_collision_penalty(t, obstacles) for t in candidates
    ])

    scenes.append((scores, kin, safety))


print("weight  kin_changes  safety_changes  combined_changes")

for weight in weights:
    changes = [0, 0, 0]

    for scores, kin, safety in scenes:
        baseline = int(np.argmax(scores))

        selected = [
            np.argmax(scores - weight * kin),
            np.argmax(scores - weight * safety),
            np.argmax(scores - weight * kin - weight * safety),
        ]

        for i, index in enumerate(selected):
            changes[i] += int(index != baseline)

    print(
        f"{weight:>6}  "
        f"{changes[0]:>11}  "
        f"{changes[1]:>14}  "
        f"{changes[2]:>16}"
    )
