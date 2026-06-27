import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

from autotune_inflight import select_near_optimal_window


class InflightSelectionTests(unittest.TestCase):
    def test_smallest_near_optimal_window_is_selected(self):
        results = [
            {"max_inflight": 1, "throughput_samples_s": 0.583, "average_microbatch_latency_ms": 1715.2},
            {"max_inflight": 2, "throughput_samples_s": 1.038, "average_microbatch_latency_ms": 1742.7},
            {"max_inflight": 4, "throughput_samples_s": 1.037, "average_microbatch_latency_ms": 1740.5},
            {"max_inflight": 6, "throughput_samples_s": 1.039, "average_microbatch_latency_ms": 1729.4},
            {"max_inflight": 8, "throughput_samples_s": 1.039, "average_microbatch_latency_ms": 1742.5},
        ]
        best = select_near_optimal_window(results, 0.99)
        self.assertEqual(best["max_inflight"], 2)


if __name__ == "__main__":
    unittest.main()
