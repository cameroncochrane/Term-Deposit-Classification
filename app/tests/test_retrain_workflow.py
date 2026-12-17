import os
from pathlib import Path
import subprocess
import tempfile
import textwrap
import unittest

WORKFLOW = Path(__file__).resolve().parents[2] / ".github/workflows/drift-monitor.yml"
MODEL = "app/models/model_pipeline_2.joblib"


def run_git(repo, *args):
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


class TestRetrainPullRequest(unittest.TestCase):
    def test_pr_is_opened_only_for_a_changed_model(self):
        workflow = WORKFLOW.read_text()
        step = workflow.split("      - name: Open PR with the retrained model\n", 1)[1]
        script = textwrap.dedent(
            step.split("        run: |\n", 1)[1].split("\n      - name:", 1)[0]
        )
        script = script.replace("${{ github.run_id }}", "123").replace(
            "${{ github.run_attempt }}", "1"
        )

        for changed in (False, True):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                repo = root / "repo"
                repo.mkdir()
                run_git(repo, "init", "-b", "main")
                run_git(repo, "config", "user.name", "Test")
                run_git(repo, "config", "user.email", "test@example.com")
                model = repo / MODEL
                model.parent.mkdir(parents=True)
                model.write_bytes(b"original")
                (repo / "mlflow.db").write_bytes(b"original")
                run_git(repo, "add", ".")
                run_git(repo, "commit", "-m", "initial")
                run_git(root, "init", "--bare", str(root / "remote.git"))
                run_git(repo, "remote", "add", "origin", str(root / "remote.git"))

                if changed:
                    model.write_bytes(b"updated")
                (repo / "mlflow.db").write_bytes(b"unrelated change")
                bin_dir = root / "bin"
                bin_dir.mkdir()
                gh = bin_dir / "gh"
                gh.write_text('#!/bin/sh\nprintf "%s\\n" "$*" > "$GH_CALL"\n')
                gh.chmod(0o755)
                env = {
                    **os.environ,
                    "PATH": f"{bin_dir}:{os.environ['PATH']}",
                    "GH_CALL": str(root / "gh-call"),
                }
                result = subprocess.run(
                    ["bash", "-e", "-c", script],
                    cwd=repo,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )

                if changed:
                    self.assertEqual(
                        run_git(repo, "branch", "--show-current"), "drift-retrain-123-1"
                    )
                    self.assertEqual(
                        run_git(repo, "show", "--format=", "--name-only", "HEAD"), MODEL
                    )
                    self.assertEqual(
                        run_git(
                            repo, "ls-remote", "--heads", "origin", "drift-retrain-123-1"
                        ).split()[1],
                        "refs/heads/drift-retrain-123-1",
                    )
                    self.assertIn("pr create", (root / "gh-call").read_text())
                else:
                    self.assertIn("Exported model is unchanged", result.stdout)
                    self.assertEqual(run_git(repo, "branch", "--show-current"), "main")
                    self.assertFalse((root / "gh-call").exists())
                    self.assertEqual(run_git(repo, "ls-remote", "--heads", "origin"), "")

                self.assertEqual(run_git(repo, "status", "--short"), "M mlflow.db")
