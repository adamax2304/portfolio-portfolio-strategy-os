from datetime import datetime, timedelta

from services import db


def test_stale_running_routine_is_reconciled_before_new_run():
    conn = db.connect(":memory:")
    db.init_db(conn)
    stale = (datetime.now() - timedelta(hours=8)).isoformat(timespec="seconds")
    old_id = conn.execute(
        "INSERT INTO routine_runs (job_name, started_at, status) VALUES (?,?, 'running')",
        ("pre_market", stale),
    ).lastrowid
    conn.commit()
    new_id = db.start_routine_run(conn, "mid_session")
    old = conn.execute("SELECT status, error FROM routine_runs WHERE id=?", (old_id,)).fetchone()
    new = conn.execute("SELECT status FROM routine_runs WHERE id=?", (new_id,)).fetchone()
    assert old["status"] == "error" and "Recovered stale run" in old["error"]
    assert new["status"] == "running"
    conn.close()
