import tempfile
import unittest
from unittest.mock import MagicMock

from perception.emit import Emitter


class EmitterValidationTests(unittest.TestCase):
    def test_invalid_event_is_not_posted(self):
        emitter = Emitter(automation_url="http://automation.test")
        emitter._session.post = MagicMock()

        try:
            self.assertFalse(emitter.emit({"event_id": "missing-required-fields"}))
            emitter._session.post.assert_not_called()
            self.assertEqual((emitter.sent, emitter.failed), (0, 1))
        finally:
            emitter.close()

    def test_invalid_event_is_not_written_to_dump(self):
        with tempfile.NamedTemporaryFile() as output:
            emitter = Emitter(dump_path=output.name)
            try:
                self.assertFalse(emitter.emit({"event_id": "missing-required-fields"}))
                self.assertEqual((emitter.sent, emitter.failed), (0, 1))
            finally:
                emitter.close()

            self.assertEqual(output.read(), b"")


if __name__ == "__main__":
    unittest.main()
