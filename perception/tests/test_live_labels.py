import unittest

from perception.live_labels import LiveLabelCache
from perception.objects import Detection


class LiveLabelCacheTests(unittest.TestCase):
    def test_cache_is_source_isolated_and_expires(self):
        cache = LiveLabelCache(refresh_seconds=0.5, ttl_seconds=2.0)
        person = Detection("person", 0.9, [[0.1, 0.1, 0.5, 0.9]])
        cache.store("camera-a", [person], captured_at=10.0, completed_at=10.1)

        camera_a, ready = cache.get("camera-a", now=11.0)
        camera_b, empty = cache.get("camera-b", now=11.0)
        expired, stale = cache.get("camera-a", now=12.1)

        self.assertEqual(camera_a, [person])
        self.assertEqual(ready["status"], "ready")
        self.assertEqual(camera_b, [])
        self.assertEqual(empty["status"], "empty")
        self.assertEqual(expired, [])
        self.assertEqual(stale["status"], "stale")

    def test_only_one_latest_refresh_slot_exists_per_source(self):
        cache = LiveLabelCache(refresh_seconds=0.5, ttl_seconds=2.0)

        self.assertTrue(cache.begin_refresh("camera-a", captured_at=10.0))
        self.assertFalse(cache.begin_refresh("camera-a", captured_at=10.1))
        cache.store("camera-a", [], captured_at=10.0, completed_at=10.2)
        self.assertFalse(cache.begin_refresh("camera-a", captured_at=10.4))
        self.assertTrue(cache.begin_refresh("camera-a", captured_at=10.6))

    def test_older_completion_cannot_replace_newer_semantics(self):
        cache = LiveLabelCache(refresh_seconds=0.5, ttl_seconds=2.0)
        newer = Detection("person", 0.95, [[0.2, 0.1, 0.6, 0.9]])
        older = Detection("bottle", 0.8, [[0.4, 0.3, 0.5, 0.7]])
        cache.store("camera-a", [newer], captured_at=11.0, completed_at=11.1)
        cache.store("camera-a", [older], captured_at=10.0, completed_at=11.2)

        detections, _ = cache.get("camera-a", now=11.3)

        self.assertEqual(detections, [newer])

    def test_negative_refresh_clears_an_older_person(self):
        cache = LiveLabelCache(refresh_seconds=0.5, ttl_seconds=2.0)
        cache.store(
            "camera-a",
            [Detection("person", 0.9, [[0.1, 0.1, 0.5, 0.9]])],
            captured_at=10.0,
        )
        cache.store("camera-a", [], captured_at=11.0)

        detections, status = cache.get("camera-a", now=11.1)

        self.assertEqual(detections, [])
        self.assertEqual(status["status"], "ready")

    def test_failed_source_metadata_is_bounded_by_max_sources(self):
        cache = LiveLabelCache(refresh_seconds=0.5, ttl_seconds=2.0, max_sources=2)

        for index in range(10):
            source_id = f"camera-{index}"
            self.assertTrue(cache.begin_refresh(source_id, captured_at=10.0 + index))
            cache.fail(source_id, "detector unavailable")

        self.assertLessEqual(len(cache._last_attempt), 2)
        self.assertLessEqual(len(cache._errors), 2)
        self.assertLessEqual(len(cache._metadata_order), 2)
        self.assertNotIn("camera-0", cache._errors)
        self.assertEqual(cache._errors["camera-9"], "detector unavailable")

    def test_dropped_refresh_metadata_is_bounded_by_max_sources(self):
        cache = LiveLabelCache(refresh_seconds=0.5, ttl_seconds=2.0, max_sources=2)

        for index in range(10):
            source_id = f"camera-{index}"
            self.assertTrue(cache.begin_refresh(source_id, captured_at=10.0 + index))
            cache.finish(source_id)

        self.assertLessEqual(len(cache._last_attempt), 2)
        self.assertLessEqual(len(cache._metadata_order), 2)
        self.assertNotIn("camera-0", cache._last_attempt)
        self.assertIn("camera-9", cache._last_attempt)


if __name__ == "__main__":
    unittest.main()
