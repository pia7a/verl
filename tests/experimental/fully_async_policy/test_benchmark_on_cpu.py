import json

import numpy as np
import pytest

from verl.experimental.fully_async_policy.benchmark import AsyncBenchmark


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.float32, np.float64])
def test_numpy_metrics_survive_four_updates(tmp_path, dtype):
    benchmark = AsyncBenchmark(tmp_path)
    for step in range(1, 5):
        with benchmark.span("param_sync", np.int32(step)):
            pass
        benchmark.save_step(step, {
            "perf/total_num_tokens": dtype(1000),
            "timing_s/step": np.float32(2.5),
            "diagnostics": {"finite": np.bool_(True), "ranks": np.arange(4, dtype=np.int32)},
        })
        rows = json.loads((tmp_path / "benchmark_steps.json").read_text())
        assert [row["step"] for row in rows] == list(range(1, step + 1))
        assert sum(row["perf/total_num_tokens"] for row in rows) == step * 1000
        assert all(row["timing_s/step"] == 2.5 for row in rows)
        assert rows[-1]["diagnostics"] == {"finite": True, "ranks": [0, 1, 2, 3]}
        events = json.loads((tmp_path / "trainer.perfetto.json").read_text())["traceEvents"]
        assert [event["args"]["step"] for event in events] == list(range(1, step + 1))
        assert all(event["dur"] >= 0 for event in events)
        assert not list(tmp_path.glob("*.tmp"))


def test_disabled_benchmark_does_not_collect():
    benchmark = AsyncBenchmark(None)
    with benchmark.span("param_sync", 1):
        pass
    benchmark.save_step(1, {"perf/total_num_tokens": np.int32(1000)})
    assert benchmark.steps == []
    assert benchmark.events == []
