import socket
import sys
import threading
import unittest
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

from tensor_protocol import recv_packet, send_packet


class ProtocolTests(unittest.TestCase):
    def test_numpy_round_trip(self):
        left, right = socket.socketpair()
        expected = np.arange(24, dtype=np.float32).reshape(2, 3, 4)

        def sender():
            with left:
                send_packet(left, {"x": expected}, {"request_id": 7})

        thread = threading.Thread(target=sender)
        thread.start()
        with right:
            arrays, metadata = recv_packet(right)
        thread.join()

        np.testing.assert_array_equal(arrays["x"], expected)
        self.assertEqual(metadata["request_id"], 7)


if __name__ == "__main__":
    unittest.main()
