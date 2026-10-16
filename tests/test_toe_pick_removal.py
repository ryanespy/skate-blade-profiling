# TOE PICK MODIFICATIONS
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.detection import detect_edges
from src.edge_extraction import extract_blade_edge
from src.profile_mapping import trace_blade_path, remove_toe_pick_region


class ToePickRemovalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        image_path = Path(__file__).resolve().parents[1] / 'data' / 'figure_skate_1.jpeg'
        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f'Missing regression image: {image_path}')
        cls.edges = extract_blade_edge(image, detect_edges(image))

    def test_user_marked_blade_start(self):
        # Target supplied by the user. The DP trace has a gap at X=453;
        # accept a nearby supported point, never synthesize a replacement.
        target = np.array([453, 1564])
        for gap in (40, 60):
            with self.subTest(max_gap=gap):
                original = trace_blade_path(self.edges, max_gap=gap, toe_pick_removal=False)
                trimmed = remove_toe_pick_region(original)
                self.assertLessEqual(np.linalg.norm(trimmed[0] - target), 25)
                self.assertGreaterEqual(trimmed[0, 0], 453)
                np.testing.assert_array_equal(trimmed, original[-len(trimmed):])

    def test_continuous_downward_blade_is_preserved(self):
        x = np.arange(1000)
        path = np.column_stack((x, 100 + .2 * x))
        np.testing.assert_array_equal(remove_toe_pick_region(path), path)

    def test_pick_fragment_before_gap_is_excluded(self):
        x = np.r_[np.arange(40), np.arange(70, 1000)]
        path = np.column_stack((x, 100 + .2 * x))
        trimmed = remove_toe_pick_region(path)
        self.assertGreaterEqual(trimmed[0, 0], 70)

    def test_short_input_is_preserved(self):
        path = np.array([[1, 2], [2, 3]])
        np.testing.assert_array_equal(remove_toe_pick_region(path), path)
# TOE PICK MODIFICATIONS END
