from __future__ import annotations

from fastapi.testclient import TestClient

from aip.backends import DesSimBackend, DesSimConfig
from aip.clock import RealClock, VirtualClock
from aip.collector import SessionInferrer
from aip.config import AdmissionMode, AIPSettings, PolicyKind
from aip.graph import DAGTracker
from aip.main import create_app
from aip.models import InferenceRequestMeta, NodeRole, RequestOutcome, TaskStatus


async def test_wave_based_planner_reservation_and_online_calibration() -> None:
    clock = VirtualClock()
    tracker = DAGTracker(block_size=16, clock=clock)

    async def scenario() -> None:
        meta = InferenceRequestMeta(
            request_id="wave-1:plan",
            tenant_id="tenant-swarm",
            session_id="wave-1",
            task_id="wave-1",
            node_id="plan",
            node_role=NodeRole.PLANNER,
            prompt_token_count=1920,
            max_output_tokens=128,
            arrival_ts_ms=clock.now_ms(),
            expected_fanout=4,
        )
        ws = tracker.register_arrival(meta)
        # Wave-1 estimate avoids full 1.6x + 4x static inflation (>280 blocks), keeping gate lean
        assert 128 <= ws.predicted_peak_blocks <= 240

        tracker.mark_admitted("wave-1", "wave-1:plan", "sim-0", reserved_blocks=128)
        tracker.update_inflight_decode_blocks("wave-1", "wave-1:plan", current_total_tokens=2240)
        ws_live = tracker.get_working_set("wave-1")
        assert ws_live is not None
        assert ws_live.active_kv_blocks >= 140

        tracker.mark_request_finished(
            "wave-1",
            "plan",
            "wave-1:plan",
            RequestOutcome(
                request_id="wave-1:plan",
                backend_id="sim-0",
                success=True,
                prompt_tokens=1920,
                output_tokens=96,
            ),
            is_terminal_node=True,
        )
        tracker.complete_task("wave-1", success=True)

        # Second identical planner incorporates updated online EWMA shape calibration
        meta2 = meta.model_copy(
            update={"request_id": "wave-2:plan", "session_id": "wave-2", "task_id": "wave-2"}
        )
        ws2 = tracker.register_arrival(meta2)
        assert ws2.predicted_peak_blocks >= 128

    await clock.run(scenario())


def test_dynamic_dag_topology_and_offload_hints() -> None:
    clock = RealClock()
    b0 = DesSimBackend(DesSimConfig(backend_id="b0", total_kv_blocks=256), clock=clock)
    cfg = AIPSettings(
        policy=PolicyKind.TASK_AWARE_FULL,
        admission_mode=AdmissionMode.BEST_EFFORT,
        offload_tool_wait_threshold_ms=1_500.0,
    )
    app = create_app(settings=cfg, backends={"b0": b0}, clock=clock)
    client = TestClient(app)

    tracker: DAGTracker = app.state.scheduler.dag_tracker
    meta = InferenceRequestMeta(
        request_id="dyn-1:root",
        tenant_id="tenant-a",
        session_id="dyn-1",
        task_id="dyn-1",
        node_id="root",
        node_role=NodeRole.PLANNER,
        prompt_token_count=512,
        max_output_tokens=64,
        arrival_ts_ms=clock.now_ms(),
        expected_fanout=1,
        expected_tool_wait_ms=1000.0,
        tool_queue_depth=4,  # scales expected tool wait >= 2000ms -> offload eligible
    )
    tracker.register_arrival(meta)
    tracker.mark_admitted("dyn-1", "dyn-1:root", "b0", reserved_blocks=36)

    resp = client.post(
        "/v1/aip/tasks/dyn-1/topology",
        json={"added_children": 3, "parent_node_id": "root"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert body["total_siblings"] == 4
    assert body["predicted_peak_blocks"] >= 44

    # Finish turn -> enters WAITING_TOOL with offload_eligible=True because wait >= 1500ms
    tracker.mark_request_finished(
        "dyn-1",
        "root",
        "dyn-1:root",
        RequestOutcome(
            request_id="dyn-1:root",
            backend_id="b0",
            success=True,
            prompt_tokens=512,
            output_tokens=32,
        ),
        is_terminal_node=False,
    )
    ws = tracker.get_working_set("dyn-1")
    assert ws is not None
    assert ws.status == TaskStatus.WAITING_TOOL
    assert ws.offload_eligible is True


async def test_session_inferrer_learns_output_p75_and_burst_fanout() -> None:
    clock = VirtualClock()

    async def scenario() -> None:
        inferrer = SessionInferrer(clock=clock, block_size=16)
        shared = "System architecture and repository guidelines. " * 12

        _, _, hashes, _ = inferrer.infer("tenant-x", "client-a", shared + "Run 0")
        sys_hash = inferrer.compute_sys_prefix_hash(hashes)
        for out_tok in (40, 80, 120, 320):
            inferrer.observe_outcome(
                tenant_id="tenant-x", sys_prefix_hash=sys_hash, output_tokens=out_tok
            )
        p75 = inferrer.get_predicted_output_p75("tenant-x", sys_hash, default=512)
        assert 100 <= p75 <= 320

        # Rapid parallel arrivals sharing same prefix within 250ms train burst fanout
        for i in range(1, 5):
            inferrer.infer("tenant-x", f"worker-{i}", shared + f"Branch {i}")
        assert inferrer.get_expected_fanout("tenant-x", sys_hash) >= 2

    await clock.run(scenario())
