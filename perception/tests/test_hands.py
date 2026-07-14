import unittest
from types import SimpleNamespace

from perception.hands import hand_boxes_from_pose_result


class _Values:
    def __init__(self, values):
        self.values = values

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.values


def _pose_result(left_wrist_conf=0.9, right_wrist_conf=0.8):
    points = [[0.0, 0.0, 0.0] for _ in range(17)]
    points[7] = [55.0, 45.0, 0.9]
    points[8] = [145.0, 45.0, 0.9]
    points[9] = [45.0, 60.0, left_wrist_conf]
    points[10] = [155.0, 60.0, right_wrist_conf]
    return SimpleNamespace(
        keypoints=SimpleNamespace(data=_Values([points])),
        boxes=SimpleNamespace(
            xyxy=_Values([[30.0, 10.0, 170.0, 190.0]]),
            conf=_Values([0.95]),
        ),
    )


class HandPoseBoxTests(unittest.TestCase):
    def test_builds_one_normalized_box_per_confident_wrist(self):
        boxes, confidences = hand_boxes_from_pose_result(
            _pose_result(),
            (200, 200),
            keypoint_conf=0.45,
        )

        self.assertEqual(len(boxes), 2)
        self.assertEqual(confidences, [0.925, 0.872])
        self.assertTrue(all(0.0 <= value <= 1.0 for box in boxes for value in box))
        self.assertTrue(all(box[2] > box[0] and box[3] > box[1] for box in boxes))

    def test_does_not_claim_a_hand_for_an_unreliable_wrist(self):
        boxes, confidences = hand_boxes_from_pose_result(
            _pose_result(left_wrist_conf=0.1, right_wrist_conf=0.2),
            (200, 200),
            keypoint_conf=0.45,
        )

        self.assertEqual(boxes, [])
        self.assertEqual(confidences, [])


if __name__ == "__main__":
    unittest.main()
