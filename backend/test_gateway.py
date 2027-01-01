import os
import tempfile
import unittest

import app


class GatewayPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.original_path = app.DB_PATH
        app.DB_PATH = os.path.join(self.tmp.name, "jobs.sqlite3")
        app.init_db()

    def tearDown(self):
        app.DB_PATH = self.original_path
        self.tmp.cleanup()

    def test_events_are_sequenced_and_persisted(self):
        with app.db() as conn:
            conn.execute(
                "INSERT INTO jobs(id,status,created,updated,model) VALUES(?,?,?,?,?)",
                ("job-test", "running", 1.0, 1.0, "Qwen3-4B"),
            )
        first = app.event_write("job-test", {"type": "delta", "content": "Hello"})
        second = app.event_write("job-test", {"type": "done"})
        self.assertEqual((first, second), (1, 2))
        with app.db() as conn:
            rows = conn.execute(
                "SELECT seq,payload FROM events WHERE job_id=? ORDER BY seq",
                ("job-test",),
            ).fetchall()
        self.assertEqual([row["seq"] for row in rows], [1, 2])
        self.assertEqual([__import__("json").loads(row["payload"])["type"] for row in rows],
                         ["delta", "done"])

    def test_startup_marks_inflight_jobs_interrupted(self):
        with app.db() as conn:
            conn.execute(
                "INSERT INTO jobs(id,status,created,updated,model) VALUES(?,?,?,?,?)",
                ("job-running", "running", 1.0, 1.0, "Qwen3-4B"),
            )
        app.init_db()
        with app.db() as conn:
            row = conn.execute("SELECT status,error FROM jobs WHERE id='job-running'").fetchone()
        self.assertEqual(row["status"], "interrupted")
        self.assertIn("restarted", row["error"])


if __name__ == "__main__":
    unittest.main()
