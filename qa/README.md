# Qualification

Builds, fixture tests and generated-signal qualification need only this checkout,
Rust and Python 3.11+. The desktop/QA audio dependencies require the platform SDK
(on Linux, install ALSA development headers). The workflow uses checked-in
fixtures and generates its audio signals locally.

```sh
cargo run --example generate_test_audio
cargo test --release --workspace --all-features
cargo clippy --workspace --all-features --all-targets -- -D warnings
cargo run --release -p timestretch-qa -- quality --strict
python3 -B tools/qualify.py --output target/qualification-new --strict
```

The full host matrix takes about 45 minutes. `--quick` exercises each stage with
fewer conditions; it cannot pass full protocol gates. Device tests are opt-in:
add `--device-seconds 15` for muted playback on the default device. Without that
option the report says device testing was not measured. With it, `--strict`
also requires the physical-device gates. Human listening is a separate review.

Stages are `fixtures`, `renders`, `micro`, `quality`, `core`, `session`, `audit`,
`playback`, `boundary`, `device`, `listening` and `report`. Existing directories
pin their executable and source revision. Use a fresh directory after changes.
Reports retain raw JSON, scalar CSV, source/binary hashes and an HTML overview.
The CLI and report require one passing measurement for each
[quality metric](../tools/qa/quality_metrics.txt) per available backend.
Run the generator above from the workspace root to create
`test_audio/edm_mix.wav` for the level check.

To reproduce the transport soak and measure the cost of applying queued
controls, run the following commands. The soak checks delivered frames, applied
commands, loop wraps and EOF drains every 5,000 randomized events. The timing
probe reports the median first call and full burst for `advance(1)` over nine
trials. These timings depend on local hardware and load.

```sh
cargo test --release -p timestretch --test session_soak -- --include-ignored --nocapture
cargo test --release -p timestretch-qa control_bursts -- --ignored --nocapture
```

Checked-in native fixtures preserve independent component/scheduler expectations
and numerical tolerances. Quality checks use one fixed portable evaluator.
Generated signals cover impulses, tones, multitones, noise, silence and stereo
(including antiphase), at native rates, mono/stereo and three duration ratios.
The same-configuration `render_corpus.py --compare PREVIOUS_RENDER_DIRECTORY`
option detects output regressions; it is not an independent quality oracle.

```sh
# Optional user-supplied float WAVs; generated signals are also included.
python3 -B tools/listen.py --output target/audition track.wav
python3 -m http.server 8000 --directory target/audition
```

The listener conceals current provider labels and synchronizes playback. Raw,
common-gain and loudness-matched copies have recorded gains. Its descriptive
scores use Portable output as the comparison anchor, not an ideal audio target.
Neither alignment correction nor listening gain affects scored files.

The public-corpus BPM and Rubber Band integration checks remain optional local
checks and dedicated CI jobs. `scripts/fetch_public_corpus.sh` obtains the public
inputs; `rubberband_reference_gate` uses the publicly available Rubber Band CLI
with its existing bounds. They are separate from self-contained qualification.

## Reviewing performance on pull requests

The [Performance workflow](../.github/workflows/performance.yml) compares the
base and head commits in release mode with one compiler on the same runner.
It measures Portable on Linux and Accelerate on macOS. Each backend exercises
the native core and public session with generated stereo audio at 48 kHz
(256 frames, 0.95× tempo) and 96 kHz (64 frames, 2× tempo).

Each run warms up for 64 blocks and times 10,000 more. The report shows
the median percentage change across six pairs with alternating build order.
Look for **lower throughput** or **higher p99 block time**. Review flags start
at a 5% throughput loss or 10% p99 increase. High flags start at 10% or 20%
respectively. Repeat flagged results on idle hardware before attributing a
slowdown to the patch. Timings are advisory while we measure runner variance.
Invalid measurements and Rust processing allocations fail the job. The library
tests separately enforce the 50× real-time beat-grid analysis floor in release
builds. Use full qualification for playback and device deadlines.

The [comment workflow](../.github/workflows/performance-comment.yml) updates a
single bot comment for the current PR revision, including fork contributions.
The read-only benchmark job produces data. The publisher runs from the default
branch, verifies the PR and revisions, and formats numeric samples itself.
Check the commit IDs and workflow link before merging. Download the artifacts
for per-block timings, binary hashes and paired measurements. PR runs retain
them for 14 days. Pushes to main compare against the previous tip and retain
them for 90 days to help identify gradual slowdowns.

To repeat a comparison with two release builds of `timestretch-qa`, run from
the workspace root with a fresh output directory. Supply full Git commit IDs.
Use `--backend apple` for Accelerate on macOS.

```sh
python3 -B tools/compare_performance.py "$BASE_BINARY" "$HEAD_BINARY" \
  --backend rust --base-sha "$BASE_SHA" --head-sha "$HEAD_SHA" \
  --output target/performance-new
```
