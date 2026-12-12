import numpy as np


def calculate_kinematic_penalty(trajectory, time_step = 0.5, max_acceleration = 4.0, max_curvature = 0.2, max_lateral_acceleration = 3.0, max_jerk = 5.0):
    if time_step <= 0:
        raise ValueError("time step must be positive")

    if len(trajectory) < 4:
        return 0.0

    points = np.vstack((np.zeros(3), trajectory))

    dx = np.diff(points[:, 0])
    dy = np.diff(points[:, 1])
    distances = np.hypot(dx, dy)

    headings = points[:-1, 2]
    speeds = (dx * np.cos(headings) + dy * np.sin(headings)) / time_step

    accelerations = np.diff(speeds) / time_step
    jerk = np.diff(accelerations) / time_step

    heading_changes = np.arctan2(np.sin(np.diff(points[:, 2])), np.cos(np.diff(points[:, 2])))

    curvature = np.zeros_like(distances)
    moving = distances > 0.1
    curvature[moving] = (np.abs(heading_changes[moving]) / distances[moving])

    lateral_acceleration = speeds ** 2 * curvature

    acceleration_penalty = np.mean(np.maximum(np.abs(accelerations) - max_acceleration, 0) ** 2)

    curvature_penalty = np.mean(np.maximum(curvature - max_curvature, 0) ** 2)

    lateral_penalty = np.mean(np.maximum(lateral_acceleration - max_lateral_acceleration, 0) ** 2)

    jerk_penalty = np.mean(np.maximum(np.abs(jerk) - max_jerk, 0) ** 2)

    return float(acceleration_penalty + curvature_penalty + lateral_penalty+ jerk_penalty)
