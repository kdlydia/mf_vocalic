#pragma once

#include <MayaFlux/Kakshya/NDData/Tensor.hpp>
#include <MayaFlux/Kakshya/Source/DynamicSoundStream.hpp>

#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace MayaFlux::Yantra {

/// Half open sample range of a take, at the take's rate.
using SampleRange = std::pair<uint64_t, uint64_t>;

/**
 * @struct VocalicSplit
 * @brief A take cut into its speech, and with the phoneme network, into vowels and consonants.
 *
 * Every range is a range of the take, and every audio stream is cut from the
 * take as recorded, at its rate, the pieces joined end to end. A stream is null
 * when there is nothing in it.
 */
struct VocalicSplit {
    /// Rate and length of the take.
    uint32_t sample_rate { 0 };
    uint64_t frames { 0 };

    /// Speech intervals (Silero voice activity).
    std::vector<SampleRange> speech;
    /// For each speech interval: the share of its windows that are voiced, and their median pitch in Hz (0 when none is).
    std::vector<double> voiced_fraction;
    std::vector<double> f0;
    std::shared_ptr<Kakshya::DynamicSoundStream> speech_audio;

    /// With the phoneme network: vowel ranges (trimmed to voiced stretches when trim_vowels is on) and consonant ranges.
    std::vector<SampleRange> vowels;
    /// The ARPABET symbol of each vowel range, in the same order.
    std::vector<std::string> vowel_labels;
    std::vector<SampleRange> consonants;
    std::shared_ptr<Kakshya::DynamicSoundStream> vowel_audio;
    std::shared_ptr<Kakshya::DynamicSoundStream> consonant_audio;
    /// The recognised phonemes in order, as ARPABET symbols.
    std::vector<std::string> phonemes;
    /// Whether the phoneme network ran.
    bool has_phonemes { false };

    /// Time the split took.
    double milliseconds { 0.0 };
};

/**
 * @struct VocalicSplitterConfig
 * @brief How speech is found and vowels are kept. The defaults are MayaFlux's (Silero's get_speech_timestamps).
 */
struct VocalicSplitterConfig {
    /// Speech probability at or above which speech starts.
    double threshold { 0.5 };
    /// Shortest speech kept, in seconds.
    double min_speech { 0.25 };
    /// Shortest pause that ends speech, in seconds.
    double min_silence { 0.1 };
    /// Time added on each side of a speech interval, in seconds.
    double padding { 0.03 };
    /// Trim vowels to the stretches where the voice is periodic, dropping bursts and hiss the phoneme boundaries let in.
    bool trim_vowels { true };
};

/**
 * @class VocalicSplitter
 * @brief Finds the speech in a take, and its vowels and consonants, and joins each, pauses removed.
 *
 * The take is converted to 16 kHz for MayaFlux's networks:
 * - SpeechSegmenter (Silero voice activity) finds the speech;
 * - PhonemeExtractor (HuBERT, read English) finds each phoneme within it, when
 *   the splitter is given the phoneme weights.
 *
 * The ranges are mapped back to the take and the pieces are cut from the take
 * as recorded, so they keep its full rate.
 *
 * The weights are explicit dependencies: silero_vad_16k.safetensors, and
 * optionally hubert_base_phoneme_en.safetensors. Runs on the GPU: call split()
 * from the graphics thread or a worker, never the audio thread.
 */
class VocalicSplitter {
public:
    /// Speech only.
    explicit VocalicSplitter(const Kakshya::TensorSet& vad_weights, VocalicSplitterConfig config = {});
    /// Speech, vowels and consonants.
    VocalicSplitter(const Kakshya::TensorSet& vad_weights, const Kakshya::TensorSet& phoneme_weights, VocalicSplitterConfig config = {});
    ~VocalicSplitter();

    VocalicSplitter(const VocalicSplitter&) = delete;
    VocalicSplitter& operator=(const VocalicSplitter&) = delete;

    /// Split a mono take. A recorded take is read up to its write head.
    [[nodiscard]] VocalicSplit split(Kakshya::DynamicSoundStream& take);

    /// Split mono samples at @p sample_rate.
    [[nodiscard]] VocalicSplit split(std::span<const double> samples, uint32_t sample_rate);

    [[nodiscard]] bool has_phonemes() const;
    void set_config(const VocalicSplitterConfig& config);
    [[nodiscard]] const VocalicSplitterConfig& config() const;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

/// The samples of a mono take: up to its write head when it was recorded (a recorded stream is
/// allocated past what was written), else its whole length.
[[nodiscard]] std::vector<double> take_samples(Kakshya::DynamicSoundStream& take);

/// Ranges at @p from_rate moved to @p to_rate and clamped to @p frames; empty ones are dropped.
[[nodiscard]] std::vector<SampleRange> rescale(std::span<const SampleRange> ranges, uint32_t from_rate, uint32_t to_rate, uint64_t frames);

/// The samples inside the ranges, joined in order.
[[nodiscard]] std::vector<double> join(std::span<const double> samples, std::span<const SampleRange> ranges);

/// Seconds the ranges cover at @p sample_rate.
[[nodiscard]] double seconds_of(std::span<const SampleRange> ranges, uint32_t sample_rate);

} // namespace MayaFlux::Yantra
