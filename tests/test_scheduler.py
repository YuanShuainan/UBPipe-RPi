import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

from ubpipe_scheduler import Candidate, select_throughput_first


def candidate(split, throughput, balance, first=1700.0):
    cycle = 1000.0 / throughput
    return Candidate(
        split_layer=split,
        microbatch_size=1,
        stage0_model_name=f"split_{split:02d}_stage0.onnx",
        stage1_model_name=f"split_{split:02d}_stage1.onnx",
        stage0_ms=cycle,
        stage1_ms=cycle,
        network_ms=1.0,
        downstream_ms=cycle,
        cycle_ms=cycle,
        first_result_ms=first,
        predicted_throughput=throughput,
        node0_peak_rss_mib=500.0,
        node1_peak_rss_mib=500.0,
        node0_memory_ratio=0.2,
        node1_memory_ratio=0.2,
        max_memory_ratio=0.2,
        balance_ratio=balance,
        jitter_ratio=0.01,
        hidden_transfer_bytes=393216,
        feasible=True,
        violation=0.0,
        recommended_max_inflight=2,
    )


class SchedulerSelectionTests(unittest.TestCase):
    def test_real_result_pattern_selects_split7(self):
        candidates = [
            candidate(6, 1.061, 0.22),
            candidate(7, 1.110, 0.07),
            candidate(8, 1.053, 0.33),
        ]
        index = select_throughput_first(candidates, [0, 1, 2], 0.99)
        self.assertEqual(candidates[index].split_layer, 7)

    def test_near_tie_prefers_balance(self):
        candidates = [
            candidate(6, 1.100, 0.20),
            candidate(7, 1.095, 0.03),
        ]
        index = select_throughput_first(candidates, [0, 1], 0.99)
        self.assertEqual(candidates[index].split_layer, 7)


if __name__ == "__main__":
    unittest.main()
