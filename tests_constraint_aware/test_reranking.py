import unittest
import numpy as np

from navsim.agents.diffusiondrive.constraint_aware.kinematic_constraints import calculate_kinematic_penalty
from navsim.agents.diffusiondrive.constraint_aware.trajectory_reranking import select_best_trajectory

class TestReranking(unittest.TestCase):
    def test_straight_trajectory(self):
        straight = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
        self.assertEqual(calculate_kinematic_penalty(straight), 0.0)

    def test_original_confidence_when_weights_zero(self):
        straight = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
        candidates = np.array([straight, straight])
        self.assertEqual(select_best_trajectory(candidates, [0.1, 0.9], 0, 0), 1)

    def test_high_acceleration_penalty(self):
        smooth = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
        sudden = np.array([[0., 0., 0.], [1., 0., 0.], [10., 0., 0.]])
        self.assertGreater(calculate_kinematic_penalty(sudden), calculate_kinematic_penalty(smooth))

if __name__ == '__main__':
    unittest.main()
