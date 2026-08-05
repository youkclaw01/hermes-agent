"""Tests for the decomposer module + `hermes kanban decompose` CLI surface.

The auxiliary LLM client is mocked — no network calls. Tests exercise the
prompt plumbing, response parsing, DB writes (via the real DB helper),
and the assignee-fallback logic.
"""

from __future__ import annotations

import json as jsonlib
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_decompose as decomp


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _fake_aux_response(content: str):
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = content
    return resp


def _mock_client_returning(content: str):
    client = MagicMock()
    client.chat.completions.create = MagicMock(return_value=_fake_aux_response(content))
    return client


def _patch_aux_client(content: str, *, model: str = "test-model"):
    # decompose_task now routes through call_llm (see #35566) — mock it at
    # the source module so task config, extra_body, and retries stay out of
    # unit-test scope.
    return patch(
        "agent.auxiliary_client.call_llm",
        return_value=_fake_aux_response(content),
    )


def _patch_extra_body():
    # No-op shim retained for call-site compatibility: extra_body plumbing
    # now lives inside call_llm, which _patch_aux_client already mocks.
    return patch("agent.auxiliary_client.get_auxiliary_extra_body", return_value={})


def _patch_list_profiles(names: list[str]):
    """Pretend the named profiles exist. The decomposer uses
    profiles_mod.list_profiles() to build the roster + valid-set, and
    profiles_mod.profile_exists() to resolve orchestrator/default."""
    from types import SimpleNamespace
    fake_profiles = [
        SimpleNamespace(
            name=n, is_default=(i == 0), description=f"desc for {n}",
            description_auto=False, model="m", provider="p", skill_count=1,
        )
        for i, n in enumerate(names)
    ]
    return [
        patch("hermes_cli.profiles.list_profiles", return_value=fake_profiles),
        patch("hermes_cli.profiles.profile_exists", side_effect=lambda x: x in names),
        patch("hermes_cli.profiles.get_active_profile_name", return_value=names[0] if names else "default"),
    ]


def test_decompose_with_fanout_creates_children(kanban_home):
    with kb.connect() as conn:
        tid = kb.create_task(conn, title="ship a feature", triage=True)

    llm_payload = jsonlib.dumps({
        "fanout": True,
        "rationale": "test split",
        "tasks": [
            {"title": "research", "body": "look it up", "assignee": "researcher", "parents": []},
            {"title": "build", "body": "code it", "assignee": "engineer", "parents": [0]},
        ],
    })

    patches = _patch_list_profiles(["orchestrator", "researcher", "engineer"])
    for p in patches:
        p.start()
    try:
        with _patch_aux_client(llm_payload), _patch_extra_body():
            outcome = decomp.decompose_task(tid, author="me")
    finally:
        for p in patches:
            p.stop()

    assert outcome.ok, outcome.reason
    assert outcome.fanout is True
    assert outcome.child_ids and len(outcome.child_ids) == 2

    with kb.connect() as conn:
        root = kb.get_task(conn, tid)
        c0 = kb.get_task(conn, outcome.child_ids[0])
        c1 = kb.get_task(conn, outcome.child_ids[1])
    assert root is not None
    assert c0 is not None
    assert c1 is not None
    assert root.status == "todo"
    assert c0.status == "ready"
    assert c1.status == "todo"
    assert c0.assignee == "researcher"
    assert c1.assignee == "engineer"
    assert c0.idempotency_key == f"decompose:{tid}:0"
    assert c1.idempotency_key == f"decompose:{tid}:1"


def test_decompose_fanout_false_invalid_llm_assignee_uses_default(kanban_home):
    with kb.connect() as conn:
        tid = kb.create_task(conn, title="route me safely", triage=True)

    llm_payload = jsonlib.dumps({
        "fanout": False,
        "rationale": "single unit",
        "title": "Tightened title",
        "body": "Route to fallback.",
        "assignee": "made_up",
    })

    patches = _patch_list_profiles(["orchestrator", "fallback"])
    for p in patches:
        p.start()
    try:
        with _patch_aux_client(llm_payload), _patch_extra_body(), patch(
            "hermes_cli.kanban_decompose._load_config",
            return_value={"kanban": {"default_assignee": "fallback"}},
        ):
            outcome = decomp.decompose_task(tid, author="me")
    finally:
        for p in patches:
            p.stop()

    assert outcome.ok, outcome.reason
    with kb.connect() as conn:
        task = kb.get_task(conn, tid)
    assert task is not None
    assert task.assignee == "fallback"


def test_decompose_returns_false_when_task_not_triage(kanban_home):
    with kb.connect() as conn:
        tid = kb.create_task(conn, title="x")  # ready, not triage

    patches = _patch_list_profiles(["orchestrator"])
    for p in patches:
        p.start()
    try:
        outcome = decomp.decompose_task(tid, author="me")
    finally:
        for p in patches:
            p.stop()
    assert outcome.ok is False
    assert "not in triage" in outcome.reason


def test_auto_decompose_rejects_human_triage_at_final_boundary(kanban_home):
    with kb.connect() as conn:
        tid = kb.create_task(
            conn,
            title="needs owner input",
            assignee="worker",
            triage=True,
        )
    assert decomp.list_auto_decompose_ids() == [tid]

    # Simulate the race after enumeration: the once-eligible card is promoted,
    # then reaches the block-loop human boundary before the LLM result commits.
    with kb.connect() as conn:
        assert kb.specify_triage_task(conn, tid)
        assert kb.claim_task(conn, tid, claimer="worker") is not None
        assert kb.block_task(conn, tid, reason="owner decision", kind="needs_input")
        assert kb.unblock_task(conn, tid)
        assert kb.claim_task(conn, tid, claimer="worker") is not None
        assert kb.block_task(conn, tid, reason="owner decision", kind="needs_input")

    llm_payload = jsonlib.dumps({
        "fanout": True,
        "rationale": "must not run unattended",
        "tasks": [
            {"title": "unsafe child", "assignee": "worker", "parents": []}
        ],
    })
    patches = _patch_list_profiles(["orchestrator", "worker"])
    for p in patches:
        p.start()
    try:
        with _patch_aux_client(llm_payload), _patch_extra_body():
            outcome = decomp.decompose_task(
                tid,
                author="auto-decomposer",
                require_auto_safe=True,
            )
    finally:
        for p in patches:
            p.stop()

    assert not outcome.ok
    with kb.connect() as conn:
        root = kb.get_task(conn, tid)
        task_count = conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]
    assert root is not None
    assert root.status == "triage"
    assert root.block_kind == "needs_input"
    assert task_count == 1


def test_auto_decompose_excludes_block_loop_human_triage(kanban_home):
    """A block-loop escalation is a human boundary, not rough auto-fanout input."""
    with kb.connect() as conn:
        fresh = kb.create_task(conn, title="rough feature idea", triage=True)
        human = kb.create_task(
            conn,
            title="needs an owner decision",
            assignee="worker",
        )
        assert kb.claim_task(conn, human, claimer="worker") is not None
        assert kb.block_task(
            conn, human, reason="owner decision", kind="needs_input"
        )
        assert kb.unblock_task(conn, human)
        assert kb.claim_task(conn, human, claimer="worker") is not None
        assert kb.block_task(
            conn, human, reason="owner decision", kind="needs_input"
        )
        escalated = kb.get_task(conn, human)
        assert escalated is not None
        assert escalated.status == "triage"
        assert escalated.block_recurrences == kb.BLOCK_RECURRENCE_LIMIT
        assert any(
            event.kind == "block_loop_detected"
            for event in kb.list_events(conn, human)
        )

    # Manual operators can still see and explicitly decompose either card.
    assert set(decomp.list_triage_ids()) == {fresh, human}
    # The gateway's automatic path must leave the human escalation alone.
    assert decomp.list_auto_decompose_ids() == [fresh]


def test_auto_decompose_filters_human_triage_before_limit(kanban_home):
    with kb.connect() as conn:
        with kb.write_txn(conn):
            conn.executemany(
                """
                INSERT INTO tasks (
                    id, title, status, priority, created_at, created_by,
                    block_kind, block_recurrences
                ) VALUES (?, ?, 'triage', 100, ?, 'test', 'needs_input', ?)
                """,
                [
                    (
                        f"t_{index:08x}",
                        f"human escalation {index}",
                        index,
                        kb.BLOCK_RECURRENCE_LIMIT,
                    )
                    for index in range(1000)
                ],
            )
        fresh = kb.create_task(
            conn,
            title="eligible after excluded prefix",
            triage=True,
            priority=-1,
        )

    assert decomp.list_auto_decompose_ids() == [fresh]


