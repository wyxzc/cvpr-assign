import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from filelock import FileLock

from src.generator import run_generate
from src.io_utils import read_jsonl, write_jsonl


@pytest.fixture
def generation(tmp_path, monkeypatch):
    tasks_path = tmp_path / "tasks.jsonl"
    retrieved_path = tmp_path / "retrieved.jsonl"
    answers = tmp_path / "answers.jsonl"
    tasks = [
        {"task_id": tid, "domain": "govt", "current_query": tid}
        for tid in ["first", "second"]
    ]
    retrieved = [
        {"task_id": task["task_id"], "retrieved_passages": [{"passage_id": "p", "text": "source"}]}
        for task in tasks
    ]
    write_jsonl(tasks_path, tasks)
    write_jsonl(retrieved_path, retrieved)
    client = Mock(model="model", base_url="http://localhost/v1")
    client.chat.return_value = SimpleNamespace(
        model="model", content="answer", prompt_tokens=1, completion_tokens=1,
        total_tokens=2, latency_ms=1,
    )
    monkeypatch.setattr(run_generate, "OpenAICompatClient", lambda **kwargs: client)

    def run(*options):
        monkeypatch.setattr(sys, "argv", [
            "generate", "--conversations", str(tasks_path), "--retrieved", str(retrieved_path),
            "--output", str(answers), *options,
        ])
        run_generate.main()

    return run, client, answers, retrieved_path


def test_resume_after_interruption_ignores_timing(generation):
    run, client, answers, retrieved_path = generation
    client.chat.side_effect = [client.chat.return_value, RuntimeError("interrupted")]
    with pytest.raises(RuntimeError, match="interrupted"):
        run("--resume")
    assert [r["task_id"] for r in read_jsonl(answers)] == ["first"]
    retrieved = read_jsonl(retrieved_path)
    retrieved[0]["latency_ms"] = 999
    write_jsonl(retrieved_path, reversed(retrieved))
    client.chat.side_effect = None
    client.chat.reset_mock()
    run("--resume")
    run("--resume")
    assert client.chat.call_count == 1
    assert [r["task_id"] for r in read_jsonl(answers)] == ["first", "second"]


@pytest.mark.parametrize("change", ["max_passages", "passage", "scope", "legacy"])
def test_resume_rejects_incompatible_answers(generation, change):
    run, client, answers, retrieved_path = generation
    run("--resume")
    original = answers.read_bytes()
    metadata = answers.with_suffix(".jsonl.run.json")
    options = []
    if change == "legacy":
        metadata.unlink()
    elif change == "passage":
        retrieved = read_jsonl(retrieved_path)
        retrieved[-1]["retrieved_passages"][0]["text"] = "new source"
        write_jsonl(retrieved_path, retrieved)
    elif change == "scope":
        options = ["--limit", "1"]
    else:
        options = ["--max-passages", "3"]
    client.chat.reset_mock()
    with pytest.raises(ValueError, match="new output path"):
        run("--resume", *options)
    client.chat.assert_not_called()
    assert answers.read_bytes() == original


def test_fresh_run_and_exclusive_writer(generation):
    run, client, answers, _ = generation
    run()
    with FileLock(str(answers) + ".lock"), pytest.raises(SystemExit):
        run("--resume")
    run("--limit", "1")
    assert client.chat.call_count == 3
    assert [r["task_id"] for r in read_jsonl(answers)] == ["first"]
