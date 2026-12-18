"""Performance protocol and PR publication without GitHub or audio hardware."""

import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import comment_performance as publisher
import compare_performance as perf

BASE = "a" * 40
HEAD = "b" * 40


def report(backend):
    return dict(base=BASE, head=HEAD, backend=backend, samples={
        key: [[[100, 100], [95, 104]] for _ in range(perf.PAIRS)]
        for key, _ in perf.cases()
    })


def archive(data):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr("performance.json", json.dumps(data))
        z.writestr("summary.md", "@untrusted")
    return buffer.getvalue()


class Comparison(unittest.TestCase):
    def test_use_paired_changes_and_directional_thresholds(self):
        pairs = [[[100, 20], [110, 22]], [[200, 40], [220, 44]], [[300, 60], [1, 999]]]
        self.assertEqual(perf.change(pairs, 0), 10)
        self.assertEqual(perf.change(pairs, 1), 10)
        self.assertEqual(perf.severity(15, -30), "—")
        self.assertEqual(perf.severity(-4.9, 9.9), "—")
        for loss, time, level in [(5, 10, "Review"), (10, 20, "High")]:
            self.assertEqual(perf.severity(-loss, 0), level)
            self.assertEqual(perf.severity(0, time), level)

    @patch.object(perf, "fixture")
    @patch.object(perf, "metadata", return_value={})
    @patch.object(perf, "measure")
    def test_alternate_order_preserves_base_and_candidate(self, measure, *_):
        measure.side_effect = lambda binary, *_: [100 if binary.name == "base" else 95, 12]
        with tempfile.TemporaryDirectory() as directory:
            base, head = (Path(directory) / name for name in ["base", "head"])
            base.touch()
            head.touch()
            rows = perf.compare(base, head, "rust", Path(directory) / "out")
        for workload in rows.values():
            self.assertEqual(workload, [[[100, 12], [95, 12]]] * perf.PAIRS)
        for _, config in perf.cases():
            sides = [call.args[0].name for call in measure.call_args_list if call.args[2] == config]
            self.assertEqual(sides, ["base", "head", "head", "base"] * (perf.PAIRS // 2))

    @patch.object(perf, "write")
    @patch.object(perf, "read_result")
    def test_reject_bad_measurements(self, read, _):
        row = dict(sample_rate=48000, channels=2, callback=256, callbacks=perf.BLOCKS,
                   tempo=0.95, finite=True, stress=False, warmup=64, allocations=0,
                   deallocations=0, times_ns=[100] * perf.BLOCKS)
        for changes in [dict(allocations=1), dict(deallocations=1), dict(finite=False),
                        dict(times_ns=[1]), dict(callback=64), dict(system_allocations=1)]:
            read.return_value = row | changes
            with self.assertRaises(ValueError):
                perf.measure("qa", "rust", ("session", 48000, 256, 0.95), Path("x"))

    def test_reject_wrong_or_untrusted_report(self):
        data = report("rust")
        for change in [dict(head=BASE), dict(base="bad"), dict(backend="apple"), dict(samples={})]:
            with self.assertRaises(ValueError):
                perf.validate(data | change, "rust", HEAD)
        rows = next(iter(data["samples"].values()))
        for bad in [True, "@someone", float("nan"), float("inf"), 0]:
            rows[0][1][1] = bad
            with self.assertRaises(ValueError):
                perf.validate(data, "rust", HEAD)
        rows.pop()
        with self.assertRaises(ValueError):
            perf.validate(data, "rust", HEAD)


class Publication(unittest.TestCase):
    def setUp(self):
        self.run = dict(id=42, event="pull_request", path=publisher.WORKFLOW,
                        head_repository={"id": 7}, head_branch="fork-branch", head_sha=HEAD,
                        pull_requests=[], conclusion="success", run_attempt=1, html_url="url")
        self.pr = dict(number=96, state="open", base=dict(sha=BASE, ref="main"),
                       head=dict(repo={"id": 7}, sha=HEAD, ref="fork-branch"))
        self.comments = []
        self.requests = []
        self.current = self.pr
        self.artifacts = [dict(id=i, name=f"performance-{key}", size_in_bytes=500, expired=False)
                          for i, key in enumerate(perf.BACKENDS)]
        mock = patch.object(publisher, "api", self.api)
        mock.start()
        self.addCleanup(mock.stop)

    def api(self, path, *args, body=None):
        if body is not None:
            self.requests.append((path, args, body["body"]))
            return b"{}"
        if path.startswith("pulls?"):
            return json.dumps([[self.pr]])
        if path == "pulls/96":
            return json.dumps(self.current)
        if path.startswith("issues/96/comments?"):
            return json.dumps([self.comments])
        if path.startswith("actions/runs/42/artifacts"):
            return json.dumps(dict(artifacts=self.artifacts))
        if path.startswith("actions/artifacts/"):
            return archive(report(list(perf.BACKENDS)[int(path.split("/")[2])]))
        raise AssertionError(path)

    def test_fork_create_update_and_skip_older_attempt(self):
        self.comments.append(dict(user=dict(login="other"), id=1, body=publisher.MARKER + "1 1 -->"))
        publisher.publish(self.run)
        path, args, body = self.requests.pop()
        self.assertEqual((path, args), ("issues/96/comments", ("--method", "POST")))
        self.assertEqual(body.count("| Review |"), 8)
        self.assertNotIn("@untrusted", body)
        self.comments.append(dict(user=dict(login="github-actions[bot]"), id=123, body=body))
        publisher.publish(self.run | dict(run_attempt=2))
        path, args, _ = self.requests.pop()
        self.assertEqual((path, args), ("issues/comments/123", ("--method", "PATCH")))
        publisher.publish(self.run | dict(id=41))
        self.assertFalse(self.requests)

    def test_wrong_source_and_stale_commits_never_publish(self):
        for changes in [dict(event="push"), dict(path="another.yml"), dict(head_sha=BASE),
                        dict(head_repository={"id": 6}), dict(head_branch="other"),
                        dict(conclusion="cancelled")]:
            publisher.publish(self.run | changes)
        self.current = self.pr | dict(head=dict(sha=BASE))
        publisher.publish(self.run)
        self.assertFalse(self.requests)

    def test_oversize_report_is_rejected_and_marked_incomplete(self):
        self.artifacts[0]["size_in_bytes"] = 10_000_000
        with self.assertRaises(ValueError):
            publisher.publish(self.run)
        self.assertIn("Incomplete comparison", self.requests.pop()[2])

    def test_partial_job_failure_is_visible(self):
        self.artifacts.pop()
        publisher.publish(self.run | dict(conclusion="failure"))
        body = self.requests.pop()[2]
        self.assertIn("Incomplete comparison", body)
        self.assertEqual(body.count("| Review |"), 4)
        with self.assertRaises(ValueError):
            publisher.publish(self.run)
