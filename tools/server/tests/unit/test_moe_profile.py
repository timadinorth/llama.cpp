import json
import os
import threading
import time
from pathlib import Path

import pytest
import requests

from utils import ServerPreset


server = ServerPreset.stories15m_moe()


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.stories15m_moe()
    server.n_predict = 4
    server.n_batch = 16
    server.n_ubatch = 4


def read_summary(directory: Path) -> list[dict]:
    paths = list(directory.glob("*.summary.jsonl"))
    assert len(paths) == 1
    return [json.loads(line) for line in paths[0].read_text().splitlines()]


def read_jsonl_trace(directory: Path) -> list[dict]:
    paths = list(directory.glob("*.trace.jsonl"))
    assert len(paths) == 1
    return [json.loads(line) for line in paths[0].read_text().splitlines()]


def test_off_creates_no_sidecar(tmp_path: Path):
    global server
    output = tmp_path / "unused"
    server.expert_usage = "off"
    server.start()
    response = server.make_request("POST", "/completion", data={"prompt": "Once", "n_predict": 1})
    server.stop()
    assert response.status_code == 200
    assert not output.exists()


def test_trace_request_lifecycle_and_privacy(tmp_path: Path):
    global server
    output = tmp_path / "trace"
    server.expert_usage = "trace"
    server.expert_usage_output = str(output)
    server.expert_usage_format = "cbor"
    server.start()
    response = server.make_request(
        "POST",
        "/completion",
        data={
            "prompt": "Once upon a time",
            "n_predict": 2,
            "seed": 7,
            "temperature": 0.0,
            "expert_usage_labels": {
                "language": "rust",
                "task_type": "code_generation",
                "dataset_split": "profile",
                "repository_id_hash": "sha256:" + "a" * 64,
            },
        },
    )
    server.stop()

    assert response.status_code == 200
    assert "expert_usage" not in response.body
    records = read_summary(output)
    assert records[0]["record_type"] == "run_begin"
    assert records[-1]["record_type"] == "run_end"
    assert records[-1]["dropped_record_count"] == 0
    assert records[-1]["physical_summary"]["physical_assignment_count"] > 0
    request_begin = next(record for record in records if record["record_type"] == "request_begin")
    request_end = next(record for record in records if record["record_type"] == "request_end")
    assert request_end["request_instance_id"] == request_begin["request_instance_id"]
    assert request_end["status"] == "completed"
    assert request_end["prompt_tokens_total"] == (
        request_end["prompt_tokens_cached"] + request_end["prompt_tokens_evaluated"]
    )
    assert request_end["phases"]["prefill"]["layers"]
    assert request_end["phases"]["target_decode"]["layers"]
    serialized = json.dumps(records)
    assert "Once upon a time" not in serialized
    assert '"token_ids"' not in serialized
    assert '"prompt_text"' not in serialized

    trace_paths = list(output.glob("*.trace.cborseq"))
    assert len(trace_paths) == 1 and trace_paths[0].stat().st_size > 0
    assert os.stat(output).st_mode & 0o077 == 0
    assert os.stat(trace_paths[0]).st_mode & 0o077 == 0


def test_summary_slot_reuse_and_prefix_cache(tmp_path: Path):
    global server
    output = tmp_path / "summary"
    server.expert_usage = "summary"
    server.expert_usage_output = str(output)
    server.cache_prompt = True
    server.n_slots = 1
    server.start()
    first = {
        "prompt": "A little girl lived in a village",
        "n_predict": 1,
        "temperature": 0.0,
        "cache_prompt": True,
    }
    second = {**first, "prompt": first["prompt"] + " near a forest"}
    assert server.make_request("POST", "/completion", data=first).status_code == 200
    assert server.make_request("POST", "/completion", data=second).status_code == 200
    server.stop()

    records = read_summary(output)
    begins = [record for record in records if record["record_type"] == "request_begin"]
    ends = [record for record in records if record["record_type"] == "request_end"]
    assert len(begins) == len(ends) == 2
    assert begins[0]["request_instance_id"] != begins[1]["request_instance_id"]
    assert ends[1]["prompt_tokens_cached"] > 0
    assert ends[1]["prompt_tokens_evaluated"] > 0
    assert all(end["prompt_tokens_total"] == end["prompt_tokens_cached"] + end["prompt_tokens_evaluated"] for end in ends)
    assert not list(output.glob("*.trace.*"))


def test_request_cannot_raise_profiler_ceiling(tmp_path: Path):
    global server
    output = tmp_path / "summary"
    server.expert_usage = "summary"
    server.expert_usage_output = str(output)
    server.start()
    response = server.make_request(
        "POST",
        "/completion",
        data={"prompt": "Once", "expert_usage": "trace"},
    )
    server.stop()
    assert response.status_code == 400


def test_request_can_disable_collection_below_startup_ceiling(tmp_path: Path):
    global server
    output = tmp_path / "summary"
    server.expert_usage = "summary"
    server.expert_usage_output = str(output)
    server.start()
    response = server.make_request(
        "POST",
        "/completion",
        data={"prompt": "Once", "n_predict": 2, "expert_usage": "off"},
    )
    server.stop()
    assert response.status_code == 200
    records = read_summary(output)
    assert not any(record["record_type"].startswith("request_") for record in records)
    assert records[-1]["physical_summary"]["physical_assignment_count"] == 0


def test_off_summary_trace_output_token_equivalence(tmp_path: Path):
    global server
    outputs = []
    for mode in ("off", "summary", "trace"):
        server = ServerPreset.stories15m_moe()
        server.n_predict = 8
        server.n_batch = 16
        server.n_ubatch = 4
        server.expert_usage = mode
        if mode != "off":
            server.expert_usage_output = str(tmp_path / mode)
        server.start()
        response = server.make_request(
            "POST",
            "/completion",
            data={
                "prompt": "Once upon a time",
                "n_predict": 8,
                "seed": 123,
                "temperature": 0.0,
                "return_tokens": True,
            },
        )
        server.stop()
        assert response.status_code == 200
        outputs.append(response.body["tokens"])
    assert outputs[0] == outputs[1] == outputs[2]


def test_continuous_batching_preserves_physical_and_logical_identity(tmp_path: Path):
    global server
    output = tmp_path / "trace"
    server.n_slots = 2
    server.server_continuous_batching = True
    server.expert_usage = "trace"
    server.expert_usage_output = str(output)
    server.expert_usage_format = "jsonl"
    server.start()

    barrier = threading.Barrier(3)
    responses = []

    def request(prompt: str):
        barrier.wait()
        responses.append(server.make_request(
            "POST",
            "/completion",
            data={"prompt": prompt, "n_predict": 8, "temperature": 0.0},
        ))

    threads = [
        threading.Thread(target=request, args=("Once " * 60,)),
        threading.Thread(target=request, args=("Little " * 60,)),
    ]
    for thread in threads:
        thread.start()
    barrier.wait()
    for thread in threads:
        thread.join()
    server.stop()

    assert len(responses) == 2
    assert all(response.status_code == 200 for response in responses)
    records = read_jsonl_trace(output)
    ubatches = [record for record in records if record["record_type"] == "ubatch"]
    assert any(
        len({request_id for token in record["tokens"] for request_id in token["request_instance_ids"]}) == 2
        for record in ubatches
    )


def test_disconnect_during_decode_gets_terminal_status(tmp_path: Path):
    global server
    output = tmp_path / "summary"
    server.expert_usage = "summary"
    server.expert_usage_output = str(output)
    server.start()

    response = requests.post(
        f"http://{server.server_host}:{server.server_port}/completion",
        json={
            "prompt": "Once upon a time",
            "stream": True,
            "n_predict": 512,
            "ignore_eos": True,
            "temperature": 0.0,
        },
        stream=True,
        timeout=10,
    )
    assert response.status_code == 200
    for line in response.iter_lines():
        if line.startswith(b"data: "):
            break
    response.close()

    deadline = time.time() + 5
    statuses = []
    while time.time() < deadline:
        paths = list(output.glob("*.summary.jsonl"))
        if paths:
            records = [json.loads(line) for line in paths[0].read_text().splitlines()]
            statuses = [record["status"] for record in records if record["record_type"] == "request_end"]
            if statuses:
                break
        time.sleep(0.05)
    server.stop()
    assert statuses == ["client_disconnected"]


def test_prediction_deadline_gets_timeout_status(tmp_path: Path):
    global server
    output = tmp_path / "summary"
    server.expert_usage = "summary"
    server.expert_usage_output = str(output)
    server.start()
    response = server.make_request(
        "POST",
        "/completion",
        data={
            "prompt": "Once upon a time",
            "n_predict": 128,
            "ignore_eos": True,
            "t_max_predict_ms": 1,
            "temperature": 0.0,
        },
    )
    server.stop()
    assert response.status_code == 200
    ends = [record for record in read_summary(output) if record["record_type"] == "request_end"]
    assert [record["status"] for record in ends] == ["timeout"]


def test_sleep_resume_keeps_run_id_namespaces_monotonic(tmp_path: Path):
    global server
    output = tmp_path / "trace"
    server.expert_usage = "trace"
    server.expert_usage_output = str(output)
    server.expert_usage_format = "jsonl"
    server.sleep_idle_seconds = 1
    server.start()
    request = {"prompt": "Once upon a time", "n_predict": 2, "temperature": 0.0}
    assert server.make_request("POST", "/completion", data=request).status_code == 200

    deadline = time.time() + 10
    while time.time() < deadline:
        props = server.make_request("GET", "/props")
        if props.body["is_sleeping"]:
            break
        time.sleep(0.1)
    else:
        raise AssertionError("server did not enter sleeping state")

    assert server.make_request("POST", "/completion", data=request).status_code == 200
    server.stop()
    records = read_jsonl_trace(output)
    ubatches = [record for record in records if record["record_type"] == "ubatch"]
    keys = [
        (record["model_context_id"], record["graph_execution_id"], record["ubatch_id"])
        for record in ubatches
    ]
    assert len(keys) == len(set(keys))
    assert keys == sorted(keys)


@pytest.mark.parametrize(
    "labels",
    [
        {"repository_id_hash": "github.com/private/repository"},
        {"task_type": "arbitrary_free_form_value"},
        {"conversation_turn_index": -2},
        {"language": "../../secret"},
    ],
)
def test_workload_labels_are_strictly_allow_listed(tmp_path: Path, labels: dict):
    global server
    output = tmp_path / "summary"
    server.expert_usage = "summary"
    server.expert_usage_output = str(output)
    server.start()
    response = server.make_request(
        "POST",
        "/completion",
        data={"prompt": "Once", "expert_usage_labels": labels},
    )
    server.stop()
    assert response.status_code == 400
