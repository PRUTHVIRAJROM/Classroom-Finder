import unittest

import numpy as np

try:
    from agent.camera_agent import decode_yolo_people
except ImportError:          # OpenCV not installed: skip
    decode_yolo_people = None


@unittest.skipIf(decode_yolo_people is None, "OpenCV not installed")
class DecodeTest(unittest.TestCase):
    def test_two_people_and_a_duplicate(self):
        out = np.zeros((1, 84, 8400), dtype=np.float32)
        for i, (cx, cy, w, h, s) in enumerate([(100, 200, 50, 100, .9), (102, 202, 50, 100, .8), (400, 300, 60, 120, .7)]):
            out[0, :5, i] = (cx, cy, w, h, s)
        out[0, 5, 5000] = 0.99                 # a different class (bicycle): must be ignored
        boxes = decode_yolo_people(out, 1.0, 0, 0, 640, 640)
        self.assertEqual(len(boxes), 2)        # the duplicate is merged

    def test_empty(self):
        self.assertEqual(decode_yolo_people(np.zeros((1, 84, 8400), np.float32), 1, 0, 0, 640, 640), [])


if __name__ == "__main__":
    unittest.main()
