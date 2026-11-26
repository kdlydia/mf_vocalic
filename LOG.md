# Log

Working notes for mf_vocalic and R261107. Newest at the bottom.

## 2026-11-07

Recorder: BufferPipeline can record if it is wrapped. `capture_input_from` makes a new listener on an output channel each call, so the mic reaches the speakers. `PipelineRecorder` registers one listener and never puts it on an output. The input listener is rewritten on every input call, so a capture sees fresh data without the chain running. Each take is a pipeline run with `execute_for_cycles`; the frame count ends the take and the cycle count is only a cap (half the blocks are silent and skipped). Stopping sets a flag the capture reads on the audio thread. The take is copied out with `snapshot` once the audio thread has marked it done.

Split: `Vocalic::Classify` (an Analyzer) and `Vocalic::Separate` (an Extractor), catalogued in an `OperationRegistry` and composed in a `ComputationGrammar`. Settings go per call through `ExecutionContext::facets`.

Shaders: a GLSL string in `GpuComputeConfig::shader_path` fails, since the foundry cannot tell its stage. `ShaderSpec::Assemble` with an `MF_KERNEL` body, then `config_from_spec` and `bindings_from_spec`, is the way. The emitter adds no bounds check and starts bindings at 0.

First features kernel ran one thread per frame and was slower than the CPU (539 ms against 857 ms for 10 s). Splitting the lag search over 16 threads per frame: 126 ms against 1.66 s for 20 s. GPU and CPU labels agree on every frame.

An exception inside a `schedule_sequence` task ends the program (the coroutine terminates). The app catches around the split.

Next: try it on real speech and tune voicing and the vowel floor; nasals count as vowels.

## 2026-11-09

New nightly (main a8aeb5f5). Install it from the AUR clone after deleting the cached tarball: every nightly has the same file name, so paru and makepkg reused the old one.

Classifier on the new dispatch API: one context, five shared buffers, and features, reduce and labels recorded into one submission with `record_stages`. The loudest frame is found on the GPU with `atomicMax` on its float bits. 12 ms for 1.25 s, against about 25 ms with two contexts; labels still match the CPU on every frame. ShaderSpec kernels still use set 0 bindings (pushed now); ShaderSpec has no pointer arguments yet.

Live mode: `VocalicGate`. AUDIO_PARALLEL and `AudioContextProcessor` run on the graphics thread once per frame, which cannot carry 48 kHz audio, and there is no mic path into that unit yet. So the voice stays on the audio thread: a ring, played back 0.12 s late, gated by labels that `analyse()` computes on the GPU from the graphics thread. Offline test: vowel mode passes all of the vowel and none of the noise, consonant mode the reverse.

The player now normalises each stream to a 0.9 peak (takes were too quiet).

Next: try live mode and the split on real speech; tune voicing and the vowel floor.

## 2026-11-11

New nightly: main `12aaf8aa` merged develop (tensor stack, `IntervalExtractor`, `PhonemeAnalyzer`, `Kriya::record`). Two changes were needed to build against it:
- A `Datum` carries its container in a typed facet now, so `result.container = input.container` became `result.facets = input.facets`.
- `PipelineRecorder` is gone. Takes come from `MayaFlux::record` / `Kriya::record` in the app.

The R261110 bench checked `record` on the real mic, at 48 kHz with a 512-sample block:
- 3 s gave 144,384 frames, as expected. One all-zero block came at the very start; there were no repeats.
- `record_into` through the same listener for 1 s gave 48,128 frames, as expected.
- Stopping with `end()` at 0.7 s gave 66 blocks.

So the gaps and repeats `PipelineRecorder` skipped don't happen with it. A recorded stream's `get_num_frames()` is its allocated size (it grows in powers of two), so `split_take` reads up to `get_write_head(0)`.

The offline test now records a sine with `Kriya::record` in the test rig: the write head is exactly the cycles times the block, the error is zero, and `end()` stops the take. All tests pass.

R261107 uses `MayaFlux::record` through a small `Takes` struct. Its input meter reads `VocalicGate::level()`, and its input settings moved to `mayaflux.json`.

`IntervalScanner` in place of `VocalicTidy`: a new offline test runs 1,000 random raw label sequences (301,000 frames) through both. The scanner used two columns, vowel gated by voice, with lengths in frames.
- It matches exactly with `min_run` = `min_vowel_frames` - 1 (9) and `min_gap` = `fill_gap_frames` (6). Every other pairing differs.
- So a run *not longer than* `min_run` is dropped, as the CPU header says, and a gap of up to `min_gap` frames is bridged. The GPU extractor's header says "shorter than" for both.
- In samples: `min_run` = 9 × hop and `min_gap` = 6 × hop.

The ComputeMatrix rewrite is still uncommitted.

## 2026-11-12

Redone on MayaFlux's speech classes, speech first. Upstream's live harness (`speech.hpp`) showed the pattern: record with `record`, run `SpeechSegmenter`, play through a sampler.

- **The module is now `VocalicSplitter`.** It converts a take to 16 kHz for `SpeechSegmenter` (Silero voice activity), maps the speech intervals back to the take, and joins the speech cut from the take as recorded, so it keeps 48 kHz. Each interval gets its voiced share and pitch.
- **Removed:**
  - the classifier, shaders and stages, the CPU twin, the grammar, the extractor, the live gate and the player;
  - the ComputeMatrix rewrite.
  The whole working tree before this, with the uncommitted rewrite, is in `../mf_vocalic-wip-20261112/`; the committed version is `ff7b471`.
- **The crash.** `SpeechSegmenter` (like `VadAnalyzer` and `PhonemeAnalyzer`) aborted with "double free or corruption (out)" in release builds.
  - Cause: MayaFlux is built with `-mavx -mavx2 -mfma` (`cmake/compiler_config.cmake`), but projects aren't, so Eigen's heap alignment differs, 32 bytes against 16. Its matrices are made in the library and freed in the project.
  - Fixed here by adding the flags to the installed `MayaFluxConfig.cmake` with a local script, run after each nightly install (no longer needed since MayaFlux #186).
- **Tests:** offline, 13 checks pass (record take, `take_samples`, `rescale`, `join`).
- **R261107:** `VOCALIC_CHECK=1` split the nine saved takes in the engine at 3–441 ms each.

Then the vowels and consonants:
- **The split:** with the HuBERT weights, `VocalicSplitter` runs `PhonemeExtractor` once, with the `VOWELS` selection and the voicing gate.
  - The vowels are its regions, trimmed to voiced stretches.
  - The consonants are the non-vowel phonemes of its record, so HuBERT runs once.
  - Both are cut from the 48 kHz take.
- **The player:** `VocalicPlayer` is back, so R261107 keeps its old controls: record, the vowels <-> consonants balance, and the vowel and consonant speeds. The live toggle is gone with the live gate.
- **First results:**
  - 4.6 s for an 8 s take.
  - Vowels and consonants cover much less than the speech: 2.2 s of 6.1 s on one take.
  - Some takes give speech but no phonemes.

Next: listen to how the split sounds on real speech; then the live mode again, or tune `trim_vowels` and the speech settings.

