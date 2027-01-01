import unittest

import numpy as np
from scipy.sparse import csc_array

from score_aml_cells import classify, unit


class AssignmentTest(unittest.TestCase):
    def test_reference_direction_is_independent_of_depth(self):
        counts = csc_array([[9, 90, 0, 2], [1, 10, 42, 18]])
        refs = [unit(np.array([3, 1])), unit(np.array([1, 3]))]
        np.testing.assert_array_equal(classify(counts, refs), [0, 0, 1, 1])

    def test_ties_stop_scoring(self):
        with self.assertRaisesRegex(ValueError, "tie"):
            classify(csc_array([[1], [1]]), np.eye(2))
