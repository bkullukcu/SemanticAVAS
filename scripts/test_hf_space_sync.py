"""Offline contracts for the trusted deployment boundary."""
import copy
import unittest
from hf_space_sync import REPO, verify_trigger, verify_public_text

SHA = "a" * 40


def event():
    return {"workflow_run": {
        "name": "Tests", "path": ".github/workflows/ci.yml",
        "event": "push", "status": "completed", "conclusion": "success",
        "head_branch": "main", "head_sha": SHA,
        "head_repository": {"full_name": REPO},
        "repository": {"full_name": REPO},
    }}


class TriggerTests(unittest.TestCase):
    def check(self, payload, name="workflow_run", ref="refs/heads/main",
              sha=SHA, repository=REPO):
        verify_trigger(name, ref, sha, repository, payload)

    def test_exact_main_push(self):
        self.check(event())

    def test_manual_main(self):
        self.check({}, name="workflow_dispatch")

    def test_wrong_event_or_ref(self):
        for name, ref in [("release", "refs/heads/main"),
                          ("pull_request", "refs/heads/main"),
                          ("workflow_dispatch", "refs/heads/ai-dev"),
                          ("workflow_run", "refs/tags/v1")]:
            with self.subTest(name=name, ref=ref), self.assertRaises(RuntimeError):
                self.check(event(), name=name, ref=ref)

    def test_upstream_rejections(self):
        for key, value in [
            ("name", "Other"), ("path", ".github/workflows/other.yml"),
            ("event", "pull_request"), ("status", "in_progress"),
            ("conclusion", "failure"), ("head_branch", "ai-dev"),
            ("head_sha", "b" * 40), ("head_repository", {"full_name": "other/repo"}),
            ("repository", {"full_name": "other/repo"}),
        ]:
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                payload = copy.deepcopy(event())
                payload["workflow_run"][key] = value
                self.check(payload)

    def test_source_repository_and_current_sha(self):
        with self.assertRaises(RuntimeError):
            self.check(event(), repository="other/repo")
        with self.assertRaises(RuntimeError):
            self.check(event(), sha="b" * 40)

    def test_public_boundary(self):
        for value in ("soft" + "warex", "SO" + "FTX" + "-D-26-12345",
                      "manu" + "script", "review" + "er_benchmark"):
            with self.assertRaises(ValueError):
                verify_public_text("README.md", value)
            with self.assertRaises(ValueError):
                verify_public_text(value + ".md", "validation")
        verify_public_text("README.md", "Scientific validation and code review")


if __name__ == "__main__":
    unittest.main()
