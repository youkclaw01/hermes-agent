"""Tests for kb.decompose_triage_task — the DB-layer atomic fan-out
from the triage column. LLM-free by design.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _create_triage(conn, title="rough idea", body=None, assignee=None, tenant=None):
    return kb.create_task(
        conn,
        title=title,
        body=body,
        assignee=assignee,
        tenant=tenant,
        triage=True,
    )


def test_decompose_creates_children_and_promotes_root(kanban_home):
    with kb.connect() as conn:
        tid = _create_triage(conn, title="ship a feature")
        assert kb.get_task(conn, tid).status == "triage"

    children = [
        {"title": "research", "body": "look at prior art", "assignee": "researcher", "parents": []},
        {"title": "build it", "body": "write code", "assignee": "engineer", "parents": [0]},
    ]
    with kb.connect() as conn:
        child_ids = kb.decompose_triage_task(
            conn,
            tid,
            root_assignee="orchestrator",
            children=children,
            author="decomposer",
        )
    assert child_ids is not None
    assert len(child_ids) == 2

    with kb.connect() as conn:
        root = kb.get_task(conn, tid)
        c0 = kb.get_task(conn, child_ids[0])
        c1 = kb.get_task(conn, child_ids[1])

    # Root flipped to todo with orchestrator assignee, gated by children.
    assert root.status == "todo"
    assert root.assignee == "orchestrator"
    # First child has no internal parents → ready on recompute_ready.
    assert c0.status == "ready"
    assert c0.assignee == "researcher"
    # Second child has parents=[0] → stays in todo until c0 completes.
    assert c1.status == "todo"
    assert c1.assignee == "engineer"


def test_decompose_records_audit_comment_and_event(kanban_home):
    with kb.connect() as conn:
        tid = _create_triage(conn)
        child_ids = kb.decompose_triage_task(
            conn,
            tid,
            root_assignee="orch",
            children=[{"title": "task A", "assignee": "researcher"}],
            author="alice",
        )
    assert child_ids is not None

    with kb.connect() as conn:
        comments = kb.list_comments(conn, tid)
        events = kb.list_events(conn, tid)

    assert any("Decomposed into" in (c.body or "") for c in comments)
    assert any(ev.kind == "decomposed" for ev in events)


def test_decompose_children_inherit_execution_contract(kanban_home):
    with kb.connect() as conn:
        tid = _create_triage(conn, title="contract-bearing root")
        conn.execute(
            """
            UPDATE tasks
               SET priority = 7,
                   workspace_kind = 'worktree',
                   project_id = 'p_movie',
                   idempotency_key = 'root-contract',
                   max_runtime_seconds = 1800,
                   workflow_template_id = 'wf-release',
                   current_step_key = 'implement',
                   skills = '["real-ui-verification", "test-driven-development"]',
                   model_override = 'claude-opus-5',
                   provider_override = 'copilot',
                   reasoning_effort = 'max',
                   max_retries = 3,
                   goal_mode = 1,
                   goal_max_turns = 6,
                   session_id = 'session-parent'
             WHERE id = ?
            """,
            (tid,),
        )
        child_ids = kb.decompose_triage_task(
            conn,
            tid,
            root_assignee="orchestrator",
            children=[
                {"title": "first", "assignee": "worker"},
                {"title": "second", "assignee": "worker", "parents": [0]},
            ],
            author="auto-decomposer",
        )

    assert child_ids is not None
    with kb.connect() as conn:
        children = [kb.get_task(conn, child_id) for child_id in child_ids]

    for index, child in enumerate(children):
        assert child is not None
        assert child.priority == 7
        assert child.workspace_kind == "worktree"
        assert child.workspace_path is None
        assert child.project_id == "p_movie"
        assert child.idempotency_key == f"root-contract:decompose:{index}"
        assert child.max_runtime_seconds == 1800
        assert child.workflow_template_id == "wf-release"
        assert child.current_step_key == "implement"
        assert child.skills == ["real-ui-verification", "test-driven-development"]
        assert child.model_override == "claude-opus-5"
        assert child.provider_override == "copilot"
        assert child.reasoning_effort == "max"
        assert child.max_retries == 3
        assert child.goal_mode is True
        assert child.goal_max_turns == 6
        assert child.session_id == "session-parent"




