"""Tests for kb.decompose_triage_task — the DB-layer atomic fan-out
from the triage column. LLM-free by design.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import projects_db as pdb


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


def _create_human_triage(conn, title="needs owner input"):
    tid = kb.create_task(conn, title=title, assignee="worker")
    assert kb.claim_task(conn, tid, claimer="worker") is not None
    assert kb.block_task(conn, tid, reason="owner decision", kind="needs_input")
    assert kb.unblock_task(conn, tid)
    assert kb.claim_task(conn, tid, claimer="worker") is not None
    assert kb.block_task(conn, tid, reason="owner decision", kind="needs_input")
    task = kb.get_task(conn, tid)
    assert task is not None
    assert task.status == "triage"
    return tid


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


def test_auto_decompose_revalidates_human_triage_inside_write_txn(kanban_home):
    with kb.connect() as conn:
        tid = _create_human_triage(conn)
        task_count_before = conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]
        child_ids = kb.decompose_triage_task(
            conn,
            tid,
            root_assignee="orchestrator",
            children=[{"title": "must not exist", "assignee": "worker"}],
            author="auto-decomposer",
            require_auto_safe=True,
        )
        task_count_after = conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]
        root = kb.get_task(conn, tid)

    assert child_ids is None
    assert task_count_after == task_count_before
    assert root is not None
    assert root.status == "triage"
    assert root.block_kind == "needs_input"


def test_manual_decompose_can_resolve_human_triage(kanban_home):
    with kb.connect() as conn:
        tid = _create_human_triage(conn)
        child_ids = kb.decompose_triage_task(
            conn,
            tid,
            root_assignee="orchestrator",
            children=[{"title": "operator-approved fix", "assignee": "worker"}],
            author="operator",
        )

    assert child_ids is not None
    assert len(child_ids) == 1


def test_decompose_rejects_active_child_idempotency_collision_atomically(
    kanban_home,
):
    with kb.connect() as conn:
        tid = kb.create_task(
            conn,
            title="root",
            triage=True,
            idempotency_key="reusable-root-key",
        )
        collision_key = f"decompose:{tid}:0"
        kb.create_task(
            conn,
            title="unrelated active task",
            idempotency_key=collision_key,
        )
        task_count_before = conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]

        with pytest.raises(ValueError, match="idempotency key collision"):
            kb.decompose_triage_task(
                conn,
                tid,
                root_assignee="orchestrator",
                children=[{"title": "must roll back", "assignee": "worker"}],
            )

        task_count_after = conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]
        root = kb.get_task(conn, tid)

    assert task_count_after == task_count_before
    assert root is not None
    assert root.status == "triage"


def test_project_linked_children_have_resolvable_isolated_worktrees(
    kanban_home, tmp_path
):
    repo = tmp_path / "movie-editor"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "README.md").write_text("movie editor\n")
    subprocess.run(["git", "-C", str(repo), "add", "README.md"], check=True)
    subprocess.run(
        [
            "git", "-C", str(repo),
            "-c", "user.name=Test",
            "-c", "user.email=test@example.com",
            "commit", "-q", "-m", "init",
        ],
        check=True,
    )
    with pdb.connect_closing() as project_conn:
        project_id = pdb.create_project(
            project_conn,
            name="Movie Editor",
            folders=[str(repo)],
        )

    with kb.connect() as conn:
        root_id = kb.create_task(
            conn,
            title="root feature",
            triage=True,
            project_id=project_id,
        )
        child_ids = kb.decompose_triage_task(
            conn,
            root_id,
            root_assignee="orchestrator",
            children=[{"title": "implement layer menu", "assignee": "worker"}],
        )
        assert child_ids is not None
        child = kb.get_task(conn, child_ids[0])

    assert child is not None
    expected_path = repo / ".worktrees" / child.id
    assert child.workspace_path == str(expected_path)
    assert child.branch_name == f"movie-editor/{child.id}-implement-layer-menu"
    assert kb.resolve_workspace(child) == expected_path
    assert expected_path.is_dir()


def test_decompose_children_inherit_execution_contract(kanban_home):
    with kb.connect() as conn:
        tid = _create_triage(conn, title="contract-bearing root")
        conn.execute(
            """
            UPDATE tasks
               SET priority = 7,
                   workspace_kind = 'worktree',
                   workspace_path = ?,
                   branch_name = ?,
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
            (
                f"/tmp/movie-editor/.worktrees/{tid}",
                f"movie-editor/{tid}-contract-bearing-root",
                tid,
            ),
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
        assert child.workspace_path == f"/tmp/movie-editor/.worktrees/{child.id}"
        assert child.branch_name == f"movie-editor/{child.id}-{child.title.replace(' ', '-')}"
        assert child.project_id == "p_movie"
        assert child.idempotency_key == f"decompose:{tid}:{index}"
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




