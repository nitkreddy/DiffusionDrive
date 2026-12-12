import numpy as np
from pathlib import Path

from navsim.agents.diffusiondrive.constraint_aware.kinematic_constraints import calculate_kinematic_penalty
from navsim.agents.diffusiondrive.constraint_aware.safety_constraints import calculate_collision_penalty


folder = Path("experiments/project_evaluation")

print("token             baseline  kin_penalty  safety_penalty  min_kin  min_safety")

for file in sorted(folder.glob("*.npz")):
    data = np.load(file)
    candidates = data["candidates"]
    scores = data["scores"]
    obstacles = np.load(folder / f"{file.stem}_obstacles.npy")

    baseline = int(np.argmax(scores))

    kin = np.array([
        calculate_kinematic_penalty(t) for t in candidates
    ])

    safety = np.array([
        calculate_collision_penalty(t, obstacles) for t in candidates
    ])

    print(
        f"{file.stem}  {baseline:>3}  "
        f"{kin[baseline]:>11.3f}  "
        f"{safety[baseline]:>14.3f}  "
        f"{kin.min():>7.3f}  "
        f"{safety.min():>10.3f}"
    )
