"""Fast checks that do not require any data, network calls or checkpoints."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from config import deployment_image_size
from tile_geometry import (
    axis_starts, clip_box, invert_letterbox, letterbox, plan_tiles,
    project_letterbox, reference_class_nms,
)


class GeometryTests(unittest.TestCase):
    def test_small_photo_uses_whole_frame(self):
        _, tiles = plan_tiles(1280, 720)
        self.assertEqual(tiles, ())

    def test_wide_photo_covers_right_edge(self):
        starts = axis_starts(2400)
        self.assertEqual(starts[0], 0)
        self.assertEqual(starts[-1] + 960, 2400)
        self.assertTrue(all(b - a <= 960 for a, b in zip(starts, starts[1:])))

    def test_letterbox_round_trip(self):
        box = (11, 29, 593, 368)
        for width, height in [(1280, 720), (720, 1280), (935, 935)]:
            resize = letterbox(width, height)
            restored = invert_letterbox(project_letterbox(box, resize), resize)
            for expected, actual in zip(box, restored):
                self.assertAlmostEqual(expected, actual)

    def test_clip_invalid_and_partial_boxes(self):
        self.assertIsNone(clip_box((-5, -2, 0, 7), 8, 8))
        self.assertEqual(clip_box((-5, 0, 4, 10), 8, 8), (0, 0, 4, 8))

    def test_nms_preserves_separate_labels(self):
        same_box = (1, 2, 45, 60)
        boxes = [(*same_box, 0.9, 1), (*same_box, 0.6, 1), (*same_box, 0.7, 2)]
        self.assertEqual(reference_class_nms(boxes), [boxes[0], boxes[2]])

    def test_deployment_resolution(self):
        self.assertEqual(deployment_image_size({"deployment_image_size": 960}), 960)
        with self.assertRaises(ValueError):
            deployment_image_size({"deployment_image_size": 961})


if __name__ == "__main__":
    unittest.main()

