import numpy as np
from shapely.geometry import Polygon


def make_box(x, y, heading, length, width):
    corners = np.array([[length / 2, width / 2], [length / 2, -width / 2], [-length / 2, -width / 2], [-length / 2, width / 2], ])

    c = np.cos(heading)
    s = np.sin(heading)
    rotation = np.array([[c, -s], [s, c]])

    return Polygon(corners @ rotation.T + [x, y])


def calculate_collision_penalty(trajectory, obstacle_positions = None, safety_distance = 0.5, ego_length = 4.8, ego_width = 2.0):
    if obstacle_positions is None or len(obstacle_positions) == 0:
        return 0.0

    obstacles = [
        make_box(x, y, heading, length, width)
        for x, y, heading, length, width in obstacle_positions
    ]

    penalty = 0.0

    for x, y, heading in trajectory:
        ego = make_box(x, y, heading, ego_length, ego_width)

        for obstacle in obstacles:
            if ego.intersects(obstacle):
                penalty += 1.0 + ego.intersection(obstacle).area
            else:
                distance = ego.distance(obstacle)
                penalty += max(0.0, safety_distance - distance) ** 2

    return float(penalty / len(trajectory))
