import numpy as np
from pathlib import Path

from navsim.agents.diffusiondrive.constraint_aware.kinematic_constraints import calculate_kinematic_penalty
from navsim.agents.diffusiondrive.constraint_aware.safety_constraints import calculate_collision_penalty
from navsim.agents.diffusiondrive.constraint_aware.trajectory_reranking import select_best_trajectory


folder = Path("experiments/project_evaluation")

print("token             baseline  kinematic  safety  combined  score_gap  max_kin  max_safety")

for file in sorted(folder.glob("*.npz")):
    data = np.load(file)
    candidates = data["candidates"]
    scores = data["scores"]
    obstacles = np.load(folder / f"{file.stem}_obstacles.npy")

    baseline = int(np.argmax(scores))

    kinematic = select_best_trajectory(
        candidates, scores, kinematic_weight=1.0
    )

    safety = select_best_trajectory(
        candidates, scores, kinematic_weight=0.0,
        safety_weight=1.0, obstacle_positions=obstacles
    )

    combined = select_best_trajectory(
        candidates, scores, kinematic_weight=1.0,
        safety_weight=1.0, obstacle_positions=obstacles
    )

    kin_penalties = [
        calculate_kinematic_penalty(t) for t in candidates
    ]

    safety_penalties = [
        calculate_collision_penalty(t, obstacles) for t in candidates
    ]

    sorted_scores = np.sort(scores)
    score_gap = sorted_scores[-1] - sorted_scores[-2]

    print(
        f"{file.stem}  {baseline:>3}  {kinematic:>3}  "
        f"{safety:>3}  {combined:>3}  "
        f"{score_gap:>8.3f}  {max(kin_penalties):>8.3f}  "
        f"{max(safety_penalties):>10.3f}"
    )
