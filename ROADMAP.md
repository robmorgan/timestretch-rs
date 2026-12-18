# Roadmap

The first priority after v0.17.0 is reliable playback through seeks, tempo
changes and backend replacement. Next, improve long-term beatmatching accuracy
and measure how those changes sound on music. Checkmarks track implementation.
Release targets remain provisional until qualification.

Keep one [`StreamSession` contract](docs/SESSION_CONTRACT.md) for offline and
streaming use. Follow the [architecture guide](docs/CORE_ARCHITECTURE.md) for
ownership of DSP, independent analysis, host scheduling and devices.

## v0.17.1 — Transport correctness and predictable work

- [x] **Keep seeks aligned when tempo changes at output frame zero.** The
  [session](src/session.rs) replays buffered seek history at the new achieved
  stretch. [Regression tests](tests/session_contracts.rs) check the first
  acknowledged position, tone onset and duration at half and double speed,
  with native and converted output. The original half-speed case misplaced
  the tone by 8,320 frames (173 ms at 48 kHz).
- [x] **Keep source length consistent across prepared replacements.** The
  active source length, including an unknown length, takes precedence through
  replacement. Tests check configuration, source requests and EOF.
- [x] **Charge controls against the work quota.** Each applied control costs
  one stage. A preallocated deque preserves order without shifting the queue
  on each removal. Tests cover acknowledgement backpressure and
  [allocation-free bursts](tests/realtime_allocations.rs). The
  [timing probe](tools/qa/src/session_perf.rs) measures first-call and total
  cost for 64, 256, 1,024 and 4,096 controls.
- [x] **Exercise sustained playback in the [transport soak](tests/session_soak.rs).**
  Each 5,000-event block now includes a playback phase that must consume at
  least 48,000 frames, apply three controls, wrap twice and drain to EOF.
- [x] **Detect missing quality measurements.** The [QA CLI](tools/qa/src/quality.rs)
  and [report](tools/qualify.py) share the [required metrics](tools/qa/quality_metrics.txt).
  CI generates the level fixture before running strict QA. Missing or
  unreadable fixtures produce explicit failures.

## v0.18 — Beatmatching precision and listening tests

- [ ] **Measure long-term beat alignment.** At 48 kHz, default
  `PreservePitch` keylock reported 132.2314 BPM for a 125 → 132 BPM change.
  That achieved ratio predicts a finish about 497 ms early over five minutes
  of source audio. Render multi-minute click tracks at native and converted
  rates. Measure beat offsets throughout each track, final duration and pitch
  error for both `PreservePitch` and `PreserveDuration`.
- [ ] **Prototype fractional-hop scheduling.** Investigate carrying fractional
  error between successive integer hops in the [scheduler](crates/timestretch-core/src/processor/scheduling.rs).
  Compare against the current quantization at steady tempos and during ramps.
  Before adopting it, demonstrate lower accumulated timing error and check for
  audible modulation, transient smearing, stereo drift and CPU regressions.
  Verify achieved-ratio reporting, seek alignment and EOF accounting.
- [ ] **Broaden independent audio comparisons.** Expand the
  [Rubber Band comparison](qa/rubberband_reference_gate.rs) beyond one mono
  excerpt and two tempo changes. Use the [blind listening workflow](qa/README.md)
  on sustained vocals, piano and strings, dense mixes, distorted guitars,
  percussion, sub-bass, stereo ambience and reverb tails. Include tempo
  automation and extreme slowdowns. Record listener preferences and specific
  artifacts separately from numerical scores.

## v1.0 — Stable API and published qualification

- [ ] **Freeze the public session contract.** Document control timing and
  quota accounting, seek and replacement behavior, ratio trade-offs and error
  handling. Exercise these guarantees through the public API and examples.
- [ ] **Publish reproducible release evidence.** Run the
  [qualification protocol](benchmarks/QUALIFICATION.md) on release candidates.
  Record source and binary hashes, allocation audits, callback headroom,
  deadline misses, underruns, quality scores and listening results.
- [ ] **Publish a tested support matrix.** Identify hardware, OS, backend,
  rates, channel counts, callback sizes and host scheduling policy. Distinguish
  build and test coverage, host timing runs and physical-device measurements.
  Mark unmeasured combinations explicitly.

See [QA usage](qa/README.md) and the [release checklist](RELEASE_CHECKLIST.md)
for verification. Historical implementation notebooks are preserved separately
and are not required to run the maintained workflow.
