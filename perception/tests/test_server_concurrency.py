import asyncio
import time
import unittest

from perception import server


class ServerConcurrencyTests(unittest.IsolatedAsyncioTestCase):
    async def test_blocking_detector_work_does_not_block_event_loop(self):
        started = time.perf_counter()
        work = asyncio.create_task(server._offload(time.sleep, 0.1))

        await asyncio.sleep(0.01)

        self.assertLess(time.perf_counter() - started, 0.05)
        self.assertFalse(work.done())
        await work

    async def test_server_uses_one_lifespan_instead_of_deprecated_event_hooks(self):
        self.assertEqual(server.app.router.on_startup, [])
        self.assertEqual(server.app.router.on_shutdown, [])


if __name__ == "__main__":
    unittest.main()
