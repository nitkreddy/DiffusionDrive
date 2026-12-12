import numpy as np

from .kinematic_constraints import calculate_kinematic_penalty
from .safety_constraints import calculate_collision_penalty


def select_best_trajectory(trajectories, confidence_scores, kinematic_weight = 1.0, safety_weight = 1.0, obstacle_positions = None, time_step = 0.5, method = "weighted", confidence_margin = 8.0):
    if len(trajectories) != len(confidence_scores):
        raise ValueError("trajectory and confidence counts do not match")

    if len(trajectories) == 0:
        raise ValueError("no candidate trajectories")

    scores = np.asarray(confidence_scores).reshape(-1)

    kin = np.array([
        calculate_kinematic_penalty(t, time_step)
        for t in trajectories
    ])

    safety = np.array([
        calculate_collision_penalty(t, obstacle_positions)
        for t in trajectories
])

    penalties = kinematic_weight * kin + safety_weight * safety

    if method == "weighted":
        return int(np.argmax(scores - penalties))

    if method == "confidence":
        if confidence_margin < 0:
            raise ValueError("confidence margin must be nonnegative")

        eligible = np.where(scores >= scores.max() - confidence_margin)[0]

        best_penalty = penalties[eligible].min()
        tied = eligible[np.isclose(penalties[eligible], best_penalty)]

        return int(tied[np.argmax(scores[tied])])

    raise ValueError("unknown reranking method")
