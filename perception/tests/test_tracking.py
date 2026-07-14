import unittest

import cv2
import numpy as np

from perception.objects import Detection
from perception.tracking import (
    Candidate,
    IncidentGate,
    TemporalTracker,
    TrackingManager,
    focus_candidates,
    motion_candidates,
)


def _frame_with_box(
    top_left: tuple[int, int] | None = None,
    bottom_right: tuple[int, int] | None = None,
) -> np.ndarray:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    if top_left is not None and bottom_right is not None:
        cv2.rectangle(frame, top_left, bottom_right, (255, 255, 255), -1)
    return frame


class MotionCandidateTests(unittest.TestCase):
    def test_localizes_small_object_motion(self):
        before = _frame_with_box((40, 80), (60, 105))
        after = _frame_with_box((82, 80), (102, 105))

        candidates = motion_candidates(before, after)

        self.assertGreaterEqual(len(candidates), 1)
        self.assertTrue(all(candidate.source == "motion" for candidate in candidates))
        self.assertTrue(all(candidate.moving_hint for candidate in candidates))
        self.assertTrue(any(
            candidate.box[0] <= 82 / 320 <= candidate.box[2]
            and candidate.box[1] <= 92 / 240 <= candidate.box[3]
            for candidate in candidates
        ))
        self.assertLess(
            max(
                (candidate.box[2] - candidate.box[0])
                * (candidate.box[3] - candidate.box[1])
                for candidate in candidates
            ),
            0.15,
        )

    def test_suppresses_whole_frame_brightness_change(self):
        dark = _frame_with_box()
        bright = np.full_like(dark, 255)

        self.assertEqual(motion_candidates(dark, bright), [])

    def test_one_fast_moving_object_produces_one_box(self):
        before = _frame_with_box((40, 80), (60, 105))
        after = _frame_with_box((110, 80), (130, 105))

        candidates = motion_candidates(before, after)

        self.assertEqual(len(candidates), 1)
        self.assertLessEqual(candidates[0].box[0], 40 / 320)
        self.assertGreaterEqual(candidates[0].box[2], 130 / 320)

    def test_keeps_two_distant_moving_objects_separate(self):
        before = _frame_with_box((20, 60), (40, 85))
        cv2.rectangle(before, (230, 150), (250, 175), (255, 255, 255), -1)
        after = _frame_with_box((55, 60), (75, 85))
        cv2.rectangle(after, (270, 150), (290, 175), (255, 255, 255), -1)

        candidates = motion_candidates(before, after)

        self.assertEqual(len(candidates), 2)


class FocusCandidateTests(unittest.TestCase):
    def test_keeps_stationary_people_but_hides_other_static_objects(self):
        candidates = focus_candidates([
            Detection("person", 0.91, [[0.1, 0.1, 0.7, 0.95]]),
            Detection("bottle", 0.88, [[0.4, 0.3, 0.5, 0.7]]),
        ], [])

        self.assertEqual([candidate.label for candidate in candidates], ["person"])
        self.assertFalse(candidates[0].moving_hint)

    def test_moving_bottle_uses_semantic_label_and_suppresses_raw_motion(self):
        motion = [Candidate(
            "motion", 0.75, (0.38, 0.25, 0.53, 0.75), "motion", True,
        )]

        candidates = focus_candidates([
            Detection("bottle", 0.88, [[0.4, 0.3, 0.5, 0.7]]),
        ], motion)

        self.assertEqual([candidate.label for candidate in candidates], ["bottle"])
        self.assertTrue(candidates[0].moving_hint)

    def test_moving_hand_stays_separate_from_stationary_person(self):
        motion = [Candidate(
            "motion", 0.76, (0.5, 0.25, 0.66, 0.48), "motion", True,
        )]

        candidates = focus_candidates([
            Detection("person", 0.94, [[0.1, 0.05, 0.8, 0.95]]),
            Detection(
                "hand", 0.82, [[0.53, 0.29, 0.63, 0.43]], source="pose",
            ),
        ], motion)

        self.assertEqual([candidate.label for candidate in candidates], ["person", "hand"])
        self.assertFalse(candidates[0].moving_hint)
        self.assertTrue(candidates[1].moving_hint)
        self.assertEqual(candidates[1].source, "pose")
        self.assertNotIn("motion", [candidate.label for candidate in candidates])

    def test_hand_and_held_phone_are_both_named_without_generic_motion(self):
        motion = [Candidate(
            "motion", 0.8, (0.45, 0.25, 0.68, 0.55), "motion", True,
        )]

        candidates = focus_candidates([
            Detection("person", 0.95, [[0.1, 0.05, 0.8, 0.95]]),
            Detection("hand", 0.81, [[0.48, 0.30, 0.62, 0.48]], source="pose"),
            Detection("cell phone", 0.79, [[0.55, 0.34, 0.66, 0.51]]),
        ], motion)

        self.assertEqual(
            [candidate.label for candidate in candidates],
            ["person", "hand", "cell phone"],
        )

    def test_prefers_one_mediapipe_hand_over_overlapping_pose_fallback(self):
        motion = [Candidate(
            "motion", 0.8, (0.45, 0.25, 0.68, 0.55), "motion", True,
        )]

        candidates = focus_candidates([
            Detection("hand", 0.77, [[0.48, 0.30, 0.64, 0.50]], source="pose"),
            Detection(
                "hand",
                0.94,
                [[0.50, 0.31, 0.63, 0.49]],
                source="mediapipe-client",
            ),
        ], motion)

        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].label, "hand")
        self.assertEqual(candidates[0].source, "mediapipe-client")

    def test_unknown_moving_object_keeps_honest_motion_fallback(self):
        motion = [Candidate(
            "motion", 0.75, (0.2, 0.2, 0.4, 0.4), "motion", True,
        )]

        candidates = focus_candidates([], motion)

        self.assertEqual(candidates, motion)


class TemporalTrackerTests(unittest.TestCase):
    def test_preserves_id_and_trail_across_movement(self):
        tracker = TemporalTracker(namespace="camera_a")
        first = tracker.update([
            Candidate("person", 0.91, (0.10, 0.10, 0.30, 0.50), "yolo"),
        ], timestamp=10.0)
        second = tracker.update([
            Candidate("person", 0.93, (0.15, 0.10, 0.35, 0.50), "yolo"),
        ], timestamp=11.0)

        self.assertEqual(first[0]["track_id"], second[0]["track_id"])
        self.assertEqual(second[0]["direction"], "right")
        self.assertTrue(second[0]["moving"])
        self.assertGreater(second[0]["speed"], 0)
        self.assertEqual(len(second[0]["trail"]), 2)

    def test_returns_confirmed_track_during_one_frame_occlusion(self):
        tracker = TemporalTracker(namespace="camera_a", max_missed=2)
        tracker.update([
            Candidate("person", 0.91, (0.10, 0.10, 0.30, 0.50), "yolo"),
        ], timestamp=10.0)
        confirmed = tracker.update([
            Candidate("person", 0.92, (0.11, 0.10, 0.31, 0.50), "yolo"),
        ], timestamp=10.1)

        lost = tracker.update([], timestamp=10.2)

        self.assertEqual(len(lost), 1)
        self.assertEqual(lost[0]["track_id"], confirmed[0]["track_id"])
        self.assertEqual(lost[0]["state"], "lost")
        self.assertEqual(lost[0]["missed_frames"], 1)

    def test_expires_lost_track_after_one_second(self):
        tracker = TemporalTracker(namespace="camera_a")
        candidate = Candidate("person", 0.91, (0.10, 0.10, 0.30, 0.50), "yolo")
        tracker.update([candidate], timestamp=10.0)
        tracker.update([candidate], timestamp=10.1)

        self.assertEqual(len(tracker.update([], timestamp=11.0)), 1)
        self.assertEqual(tracker.update([], timestamp=11.11), [])

    def test_marks_a_single_frame_detection_tentative(self):
        tracker = TemporalTracker(namespace="camera_a")

        tracks = tracker.update([
            Candidate("bottle", 0.91, (0.10, 0.10, 0.30, 0.50), "yolo"),
        ], timestamp=10.0)

        self.assertEqual(tracks[0]["state"], "tentative")
        self.assertEqual(tracks[0]["kind"], "semantic")
        self.assertEqual(tracks[0]["provider"], "yolo")


class TrackingManagerTests(unittest.TestCase):
    def test_one_frame_false_positive_never_emits_an_observation(self):
        manager = TrackingManager()
        frame = _frame_with_box()

        _, _, first = manager.update(
            "camera-a",
            [Detection("person", 0.9, [[0.10, 0.10, 0.30, 0.50]])],
            frame,
            frame,
            timestamp=10.0,
            frame_seq=1,
        )
        _, _, second = manager.update(
            "camera-a", [], frame, frame, timestamp=10.1, frame_seq=2,
        )

        self.assertEqual(first, [])
        self.assertEqual(second, [])

    def test_observation_count_change_updates_one_stable_key(self):
        manager = TrackingManager()

        def person(track_id: str) -> dict:
            return {
                "track_id": track_id,
                "label": "person",
                "confidence": 0.9,
                "source": "yolo",
                "kind": "semantic",
                "provider": "yolo",
                "state": "confirmed",
                "moving": False,
            }

        first = manager._make_observations(
            "camera-a", "lobby", [person("one")], 10.0,
        )
        changed = manager._make_observations(
            "camera-a", "lobby", [person("one"), person("two")], 10.1,
        )

        self.assertEqual(len(first), 1)
        self.assertEqual(len(changed), 1)
        self.assertEqual(first[0]["payload"]["observation_key"], changed[0]["payload"]["observation_key"])
        self.assertEqual(changed[0]["payload"]["phase"], "updated")
        self.assertEqual(changed[0]["payload"]["count"], 2)

    def test_observation_emits_ended_once_after_track_grace_expires(self):
        manager = TrackingManager()

        moving = [{
            "track_id": "hand-1",
            "label": "hand",
            "confidence": 0.9,
            "source": "pose",
            "kind": "hand",
            "provider": "yolo-pose",
            "state": "confirmed",
            "moving": True,
        }]
        first = manager._make_observations("camera-a", "lobby", moving, 10.0)
        ended = manager._make_observations("camera-a", "lobby", [], 11.0)
        duplicate = manager._make_observations("camera-a", "lobby", [], 12.0)

        self.assertEqual(first[0]["payload"]["phase"], "started")
        self.assertEqual(ended[0]["payload"]["phase"], "ended")
        self.assertEqual(first[0]["payload"]["observation_key"], ended[0]["payload"]["observation_key"])
        self.assertEqual(duplicate, [])

    def test_source_eviction_emits_ended_for_active_observations(self):
        manager = TrackingManager(ttl_seconds=1.0)
        frame = _frame_with_box()
        person = Detection("person", 0.9, [[0.10, 0.10, 0.30, 0.50]])

        manager.update(
            "camera-a", [person], frame, frame, timestamp=10.0, frame_seq=1,
            location="lobby",
        )
        _, _, started = manager.update(
            "camera-a", [person], frame, frame, timestamp=10.1, frame_seq=2,
            location="lobby",
        )
        _, _, after_eviction = manager.update(
            "camera-b", [], frame, frame, timestamp=11.2, frame_seq=1,
            location="loading-dock",
        )

        self.assertEqual(started[0]["payload"]["phase"], "started")
        self.assertEqual(len(after_eviction), 1)
        self.assertEqual(after_eviction[0]["payload"]["phase"], "ended")
        self.assertEqual(after_eviction[0]["payload"]["stream_id"], "camera-a")
        self.assertEqual(
            after_eviction[0]["payload"]["observation_key"],
            started[0]["payload"]["observation_key"],
        )

    def test_isolates_tracks_between_camera_streams(self):
        manager = TrackingManager()
        frame = _frame_with_box()
        detection = Detection("person", 0.9, [[0.10, 0.10, 0.30, 0.50]])

        camera_a, _, _ = manager.update(
            "camera-a", [detection], frame, frame, timestamp=10.0,
            emit_observation=False, frame_seq=1,
        )
        camera_b, _, _ = manager.update(
            "camera-b", [detection], frame, frame, timestamp=10.0,
            emit_observation=False, frame_seq=1,
        )
        camera_a_next, _, _ = manager.update(
            "camera-a",
            [Detection("person", 0.92, [[0.15, 0.10, 0.35, 0.50]])],
            frame,
            frame,
            timestamp=11.0,
            emit_observation=False,
            frame_seq=2,
        )

        self.assertNotEqual(camera_a[0]["track_id"], camera_b[0]["track_id"])
        self.assertEqual(camera_a[0]["track_id"], camera_a_next[0]["track_id"])
        self.assertEqual(camera_b[0]["box"], [0.1, 0.1, 0.3, 0.5])

    def test_stale_frame_does_not_rewind_track_state(self):
        manager = TrackingManager()
        frame = _frame_with_box()
        latest, latest_summary, _ = manager.update(
            "camera-a",
            [Detection("person", 0.9, [[0.10, 0.10, 0.30, 0.50]])],
            frame,
            frame,
            timestamp=10.0,
            emit_observation=False,
            frame_seq=10,
        )

        stale, stale_summary, observations = manager.update(
            "camera-a",
            [Detection("bottle", 0.99, [[0.70, 0.20, 0.90, 0.80]])],
            frame,
            frame,
            timestamp=11.0,
            emit_observation=True,
            frame_seq=9,
        )

        self.assertEqual(stale, latest)
        self.assertEqual(observations, [])
        self.assertTrue(stale_summary["stale_frame"])
        self.assertEqual(stale_summary["active_tracks"], latest_summary["active_tracks"])
        self.assertNotIn("bottle", stale_summary["labels"])

        current, current_summary, _ = manager.update(
            "camera-a",
            [Detection("person", 0.92, [[0.15, 0.10, 0.35, 0.50]])],
            frame,
            frame,
            timestamp=12.0,
            emit_observation=False,
            frame_seq=11,
        )
        self.assertFalse(current_summary["stale_frame"])
        self.assertEqual(current[0]["track_id"], latest[0]["track_id"])

    def test_debounces_object_observations_for_same_tracks(self):
        manager = TrackingManager()
        frame = _frame_with_box()
        detection = Detection("person", 0.9, [[0.10, 0.10, 0.30, 0.50]])

        _, _, tentative = manager.update(
            "camera-a", [detection], frame, frame, timestamp=10.0, frame_seq=1,
        )
        _, _, first = manager.update(
            "camera-a", [detection], frame, frame, timestamp=11.0, frame_seq=2,
        )
        _, _, suppressed = manager.update(
            "camera-a", [detection], frame, frame, timestamp=12.0, frame_seq=3,
        )
        _, _, after_interval = manager.update(
            "camera-a", [detection], frame, frame, timestamp=19.1, frame_seq=4,
        )

        self.assertEqual(tentative, [])
        self.assertEqual([item["event_type"] for item in first], ["objects_detected"])
        self.assertEqual(suppressed, [])
        self.assertEqual(
            [item["event_type"] for item in after_interval],
            ["objects_detected"],
        )
        self.assertEqual(
            first[0]["payload"]["observation_key"],
            after_interval[0]["payload"]["observation_key"],
        )
        self.assertEqual(first[0]["payload"]["phase"], "started")
        self.assertEqual(after_interval[0]["payload"]["phase"], "updated")

    def test_debounces_motion_observations_on_shorter_interval(self):
        manager = TrackingManager()
        before = _frame_with_box((40, 80), (60, 105))
        after = _frame_with_box((82, 80), (102, 105))

        _, _, tentative = manager.update(
            "camera-a", [], before, after, timestamp=20.0, frame_seq=1,
        )
        _, _, first = manager.update(
            "camera-a", [], before, after, timestamp=21.0, frame_seq=2,
        )
        _, _, suppressed = manager.update(
            "camera-a", [], before, after, timestamp=22.0, frame_seq=3,
        )
        _, _, after_interval = manager.update(
            "camera-a", [], before, after, timestamp=23.1, frame_seq=4,
        )

        self.assertEqual(tentative, [])
        self.assertEqual([item["event_type"] for item in first], ["movement_detected"])
        self.assertEqual(suppressed, [])
        self.assertEqual(
            [item["event_type"] for item in after_interval],
            ["movement_detected"],
        )

    def test_track_id_churn_does_not_duplicate_the_movement_feed(self):
        manager = TrackingManager()

        def moving(track_id: str) -> dict:
            return {
                "track_id": track_id,
                "label": "motion",
                "confidence": 0.8,
                "source": "motion",
                "moving": True,
            }

        first = manager._make_observations(
            "camera-a", "local_camera", [moving("trk_old")], 10.0,
        )
        suppressed = manager._make_observations(
            "camera-a", "local_camera", [moving("trk_new")], 10.1,
        )
        updated = manager._make_observations(
            "camera-a", "local_camera", [moving("trk_newer")], 12.1,
        )

        self.assertEqual(len(first), 1)
        self.assertEqual(suppressed, [])
        self.assertEqual(len(updated), 1)
        self.assertEqual(
            first[0]["payload"]["observation_key"],
            updated[0]["payload"]["observation_key"],
        )


class IncidentGateTests(unittest.TestCase):
    @staticmethod
    def _event(event_type: str) -> dict:
        return {"event_type": event_type, "payload": {}}

    def test_emits_once_until_three_clear_frames_rearm_incident(self):
        gate = IncidentGate(clear_after_misses=3)

        first = gate.filter("browser-session", [self._event("spill")], timestamp=1.0)
        ongoing = gate.filter("browser-session", [self._event("spill")], timestamp=2.0)
        gate.filter("browser-session", [], timestamp=3.0)
        gate.filter("browser-session", [], timestamp=4.0)
        still_active = gate.filter("browser-session", [self._event("spill")], timestamp=5.0)
        gate.filter("browser-session", [], timestamp=6.0)
        gate.filter("browser-session", [], timestamp=7.0)
        gate.filter("browser-session", [], timestamp=8.0)
        restarted = gate.filter("browser-session", [self._event("spill")], timestamp=9.0)

        self.assertEqual(len(first), 1)
        self.assertEqual(ongoing, [])
        self.assertEqual(still_active, [])
        self.assertEqual(len(restarted), 1)
        self.assertEqual(first[0]["payload"]["event_state"], "started")
        self.assertNotEqual(
            first[0]["payload"]["incident_id"],
            restarted[0]["payload"]["incident_id"],
        )

    def test_sources_are_independent(self):
        gate = IncidentGate()
        a = gate.filter("camera-a", [self._event("spill")], timestamp=1.0)
        b = gate.filter("camera-b", [self._event("spill")], timestamp=1.0)
        self.assertEqual(len(a), 1)
        self.assertEqual(len(b), 1)


if __name__ == "__main__":
    unittest.main()
