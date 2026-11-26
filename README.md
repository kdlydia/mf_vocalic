# mf_vocalic

Splits a recorded voice into its speech, its vowels and its consonants with MayaFlux's speech networks, and loops the vowels and consonants with a level and speed each.

Needs MayaFlux with `SpeechSegmenter` and `PhonemeExtractor` (the 11 Nov 2026 nightly or 0.6). It also needs the Silero weights, and the HuBERT weights for vowels and consonants.

## Pieces

| File | Namespace | Does |
| ---- | --------- | ---- |
| `VocalicSplitter` | `Yantra` | `split(take)`: see below. |
| `VocalicPlayer` | `Kriya` | Loops the vowel and consonant streams, one `TapSet` each, with a level and a speed per part, each scaled to a 0.9 peak. |
| `take_samples`, `rescale`, `join`, `seconds_of` | `Yantra` | The samples of a take up to its write head; ranges moved between rates; the samples inside ranges, joined; the seconds ranges cover. |

What `split(take)` does:
1. Converts the take to 16 kHz.
2. Finds the speech with `SpeechSegmenter` (Silero), and measures each stretch's voiced share and pitch.
3. With the HuBERT weights, finds the vowels and consonants with `PhonemeExtractor`. Vowels are trimmed to voiced stretches, as in upstream's `speech.hpp`.
4. Maps every range back to the take, and cuts and joins the pieces from the take as recorded, so they keep its full rate.

## Use

The app records the take, loads the weights and plays the result:

```cpp
auto vad = get_io_manager()->load_tensors("data/tensors/silero/silero_vad_16k.safetensors");
auto hubert = get_io_manager()->load_tensors("data/tensors/hubert_phoneme/hubert_base_phoneme_en.safetensors");
Yantra::VocalicSplitter splitter(*vad, *hubert);   // or splitter(*vad) for speech only
auto player = std::make_shared<Kriya::VocalicPlayer>(get_buffer_manager(), get_scheduler());

auto take = std::make_shared<Kakshya::DynamicSoundStream>(Config::get_sample_rate(), 1);
auto [pipeline, listener] = MayaFlux::record(take, 0, 8.0);
// ... later, on the graphics thread, once pipeline->is_running() is false:
auto split = splitter.split(*take);
// split.speech, split.vowels, split.consonants: ranges of the take
// split.speech_audio, split.vowel_audio, split.consonant_audio: each joined, at the take's rate
// split.voiced_fraction, split.f0: per speech interval; split.phonemes: ARPABET symbols
player->play(split.vowel_audio, split.consonant_audio);
player->level(Kriya::VocalicPart::Vowels, 0.7);
player->speed(Kriya::VocalicPart::Consonants, 0.5);
```

- **Weights:** fetch them into the project with `Weave manage . --fetch-assets`.
- **Settings** are in `VocalicSplitterConfig`, with MayaFlux's defaults: `threshold`, `min_speech`, `min_silence`, `padding`, and `trim_vowels`.
- **What to expect:**
  - The phoneme network is read English only.
  - It marks each phoneme on one frame and only estimates its edges, so vowels and consonants together cover less than the speech.
  - A take may yield speech but no phonemes, for example one that is sung or not English.
- **Timing:** a split takes about 0.6 of the take's length on an Iris Xe.
- **Threads:** `split` runs on the GPU, so call it from the graphics thread or a worker, never the audio thread.
- **Recorded takes:** `take_samples` reads a recorded take up to `get_write_head(0)`, because a recorded stream's `get_num_frames()` is its allocated size.
- **Building on x86_64:** MayaFlux is built with `-mavx -mavx2 -mfma`. Code that uses `SpeechSegmenter` and its Eigen results must be built the same way, or it aborts with "double free or corruption". MayaFlux's installed CMake config has passed the flags on since the nightly of 15 Nov 2026 (MayaFlux #186), so projects get them without doing anything.

## Tests

```sh
cmake --preset release
cmake --build --preset release
ctest --preset release
```

The tests use GoogleTest. CMake takes an installed GTest package, or downloads the pinned 1.18.0 release when there is none, so building them without a network needs GTest installed. `ctest` runs each test on its own.

These run offline, with no audio device or GPU:
- a take from `Kriya::record` is whole and read up to its write head;
- `end()` stops a take;
- ranges rescale and clamp;
- `join` keeps what is inside the ranges.

The split itself runs on the GPU; R261107 checks it in the engine with `VOCALIC_CHECK=1 ./build/R261107`.

The earlier version, with its own GPU classifier, CPU twin and live gate, is in git at `ff7b471`.
