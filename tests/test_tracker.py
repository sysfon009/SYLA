"""Unit tests for persistent experiment tracking (metrics.json, run.log, index.csv upgrade & rebuild)."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from syla.run_experiment import main as run_main
from syla.tracker import INDEX_COLUMNS, append_index_csv, rebuild_index_csv


class TestTracker(unittest.TestCase):
    def test_index_csv_schema_upgrade_and_rebuild(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Simulate an older index.csv with fewer columns
            csv_path = root / "index.csv"
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["timestamp", "exp_name", "status"])
                writer.writeheader()
                writer.writerow({"timestamp": "20261130", "exp_name": "legacy_run", "status": "OK"})

            append_index_csv(root, {"timestamp": "20261201", "exp_name": "new_run", "status": "OK", "val_acc": 0.95})

            with open(csv_path, "r", newline="", encoding="utf-8") as f:
                reader = list(csv.DictReader(f))
                self.assertEqual(len(reader), 2)
                self.assertEqual(reader[0]["exp_name"], "legacy_run")
                self.assertEqual(reader[1]["exp_name"], "new_run")
                self.assertEqual(reader[1]["val_acc"], "0.95")

    def test_cli_creates_run_log_metrics_json_and_rebuild(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rc = run_main([
                "--profile", "cpu_smoke",
                "--phase", "4",
                "--device", "cpu",
                "--out-dir", tmp,
                "--exp-name", "tracker_test",
                "--debug",
            ])
            self.assertEqual(rc, 0)
            root = Path(tmp)
            run_dirs = [p for p in root.iterdir() if p.is_dir()]
            self.assertEqual(len(run_dirs), 1)
            rd = run_dirs[0]

            self.assertTrue((rd / "run.log").exists())
            self.assertTrue((rd / "metrics.json").exists())
            self.assertTrue((root / "index.csv").exists())

            metrics = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
            self.assertIn("phase4", metrics)
            self.assertEqual(len(metrics["phase4"]["epoch_history"]), 2)
            self.assertIn("Epoch 01/02", (rd / "run.log").read_text(encoding="utf-8"))

            # Verify rebuild_index_csv reconstructs identical row count and columns
            (root / "index.csv").unlink()
            rebuild_index_csv(root)
            with open(root / "index.csv", "r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                self.assertEqual(list(reader.fieldnames or []), INDEX_COLUMNS)
                rows = list(reader)
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["exp_name"], "tracker_test")
                self.assertEqual(rows[0]["status"], "OK")


if __name__ == "__main__":
    unittest.main()
