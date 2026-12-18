"""Compare two release builds of timestretch-qa on the same host."""

import argparse
import math
import random
import re
from pathlib import Path
from statistics import median

from benchmark_backends import digest, metadata, perf_row, read_result, write
from benchmark_core import fixture

BACKENDS = {"rust": "Portable", "apple": "Accelerate"}
WORKLOADS = [(48000, 256, 0.95), (96000, 64, 2)]
PAIRS = 6
BLOCKS = 10000


def cases():
    for stage in ("core", "session"):
        for rate, block, tempo in WORKLOADS:
            yield f"{stage}-{rate}-{block}-{tempo}", (stage, rate, block, tempo)


def measure(binary, backend, workload, path):
    stage, rate, block, tempo = workload
    cmd = [binary, stage, backend, rate, 2, block, tempo, BLOCKS]
    if stage == "core":
        cmd.append(path.parent / f"{rate}.raw")
    row = read_result(cmd)
    write(path, row)
    expected = dict(sample_rate=rate, channels=2, callback=block, callbacks=BLOCKS,
                    warmup=64, allocations=0)
    if stage == "session":
        expected.update(finite=True, deallocations=0, stress=False)
    else:
        expected.update(arm=f"{backend}_core", audit=False)
    if (any(row.get(k) != v for k, v in expected.items())
            or row.get("system_allocations") not in (None, 0)
            or not math.isclose(row["tempo"], tempo, abs_tol=1e-6)
            or len(row["times_ns"]) != BLOCKS
            or any(type(t) is not int or t < 0 for t in row["times_ns"])):
        raise ValueError(f"Invalid workload, output or allocation count in {path}")
    stats = perf_row(row)
    return [stats["frames_per_second"], stats["p99_ns"]]


def compare(base, head, backend, out):
    out.mkdir(parents=True)
    write(out / "environment.json", dict(metadata(), base_binary=digest(base),
                                          head_binary=digest(head)))
    for rate, _, _ in WORKLOADS:
        fixture(out / f"{rate}.raw", rate, 2)

    order = list(cases())
    samples = {key: [] for key, _ in order}
    rng = random.Random(96)
    for rep in range(PAIRS):
        rng.shuffle(order)
        for key, workload in order:
            pair = {}
            builds = [("base", base), ("head", head)]
            if rep % 2:
                builds.reverse()
            for side, binary in builds:
                pair[side] = measure(binary, backend, workload,
                                     out / f"{key}-{rep}-{side}.json")
            samples[key].append([pair["base"], pair["head"]])
        print(f"Completed pair {rep + 1} of {PAIRS}", flush=True)
    return samples


def validate(report, backend, head):
    # Reports from pull requests are untrusted. Only fixed workloads and
    # positive numbers are rendered, never Markdown supplied by an artifact.
    if (type(report["samples"]) is not dict or report["backend"] != backend or report["head"] != head
            or not re.fullmatch("[0-9a-f]{40}", head)
            or not re.fullmatch("[0-9a-f]{40}", report["base"])
            or set(report["samples"]) != {key for key, _ in cases()}):
        raise ValueError("Unexpected revision, backend or workload")
    for pairs in report["samples"].values():
        if type(pairs) is not list or len(pairs) != PAIRS:
            raise ValueError("Incomplete performance samples")
        for pair in pairs:
            if type(pair) is not list or len(pair) != 2:
                raise ValueError("Expected a paired measurement")
            for row in pair:
                if (type(row) is not list or len(row) != 2
                        or any(type(x) not in (int, float) or not 1e-6 <= x <= 1e12 for x in row)):
                    raise ValueError("Invalid throughput or p99")


def change(pairs, metric):
    return median(100 * (b[metric] - a[metric]) / a[metric] for a, b in pairs)


def severity(throughput, p99):
    if throughput <= -10 or p99 >= 20:
        return "High"
    if throughput <= -5 or p99 >= 10:
        return "Review"
    return "—"


def markdown(reports):
    lines = [
        "| Backend | Path | Stereo workload | Throughput | p99 time | Flag |",
        "| --- | --- | --- | ---: | ---: | --- |",
    ]
    flags = []
    for backend, report in reports.items():
        for key, (stage, rate, block, tempo) in cases():
            pairs = report["samples"][key]
            fps, p99 = change(pairs, 0), change(pairs, 1)
            flags.append(severity(fps, p99))
            lines.append(
                f"| {BACKENDS[backend]} | {stage} | {rate // 1000} kHz · {block} frames · {tempo}× "
                f"| {fps:+.2f}% | {p99:+.2f}% | {flags[-1]} |"
            )
    lines.extend([
        "",
        "**Higher throughput and lower p99 processing time are better.** "
        f"Median of {PAIRS} paired changes, alternating build order, "
        f"{BLOCKS:,} blocks per run. Timings are advisory.",
        "",
        "Review at ≥5% throughput loss or ≥10% p99 increase. "
        "High at ≥10% loss or ≥20% increase. "
        "Reported workloads require zero Rust processing allocations. "
        "Device and playback deadlines are measured separately.",
    ])
    flagged = flags.count("High") + flags.count("Review")
    overview = (f"**{flagged} of {len(flags)} workloads flagged for review.**"
                if flagged else "**No timing thresholds crossed in the measured workloads.**")
    return "\n".join([overview, "", *lines])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("head", type=Path)
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    parser.add_argument("--base-sha", required=True)
    parser.add_argument("--head-sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = dict(base=args.base_sha, head=args.head_sha, backend=args.backend,
                  samples=compare(args.base.resolve(), args.head.resolve(),
                                  args.backend, args.output))
    validate(report, args.backend, args.head_sha)
    write(args.output / "performance.json", report)
    summary = (f"### Performance · `{report['base'][:8]}` → `{report['head'][:8]}`\n\n"
               + markdown({args.backend: report}) + "\n")
    (args.output / "summary.md").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
