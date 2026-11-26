#include "VocalicSplitter.hpp"

#include <MayaFlux/Kinesis/Discrete/Resample.hpp>
#include <MayaFlux/Yantra/Extractors/PhonemeExtractor.hpp>
#include <MayaFlux/Yantra/Extractors/SpeechSegmenter.hpp>

#include <chrono>
#include <cmath>
#include <optional>

namespace MayaFlux::Yantra {

namespace {

    constexpr uint32_t k_network_rate = 16000;

    uint32_t samples_at_network_rate(double seconds)
    {
        return static_cast<uint32_t>(std::lround(std::max(0.0, seconds) * k_network_rate));
    }

    SpeechSettings speech_settings(const VocalicSplitterConfig& config)
    {
        SpeechSettings speech;
        speech.threshold = config.threshold;
        speech.min_speech = samples_at_network_rate(config.min_speech);
        speech.min_silence = samples_at_network_rate(config.min_silence);
        speech.padding = samples_at_network_rate(config.padding);
        return speech;
    }

    SpeechSegmenterConfig segmenter_config(const VocalicSplitterConfig& config)
    {
        SpeechSegmenterConfig cfg;
        cfg.speech = speech_settings(config);
        cfg.speech.measure = true;
        return cfg;
    }

    PhonemeExtractorConfig extractor_config(const VocalicSplitterConfig& config)
    {
        PhonemeExtractorConfig cfg;
        // One run gives both: the regions are the vowels (gated as configured),
        // and the record holds every phoneme, so the consonants come from it.
        cfg.method = PhonemeSelection::VOWELS;
        cfg.gate.enabled = config.trim_vowels;
        cfg.speech = speech_settings(config);
        return cfg;
    }

    std::shared_ptr<Kakshya::DynamicSoundStream> stream_of(std::span<const double> samples, std::span<const SampleRange> ranges, uint32_t rate)
    {
        const auto joined = join(samples, ranges);
        if (joined.empty()) {
            return nullptr;
        }
        auto stream = std::make_shared<Kakshya::DynamicSoundStream>(rate, 1);
        stream->write_frames(std::vector<std::span<const double>> { joined }, 0);
        return stream;
    }

}

struct VocalicSplitter::Impl {
    AudioSpeechSegmenter segmenter;
    std::optional<RegionPhonemeExtractor> phonemes;
    VocalicSplitterConfig config;

    Impl(const Kakshya::TensorSet& vad, const Kakshya::TensorSet* phoneme, VocalicSplitterConfig cfg)
        : segmenter(vad)
        , config(cfg)
    {
        if (phoneme) {
            phonemes.emplace(vad, *phoneme, extractor_config(cfg));
        }
    }
};

VocalicSplitter::VocalicSplitter(const Kakshya::TensorSet& vad_weights, VocalicSplitterConfig config)
    : m_impl(std::make_unique<Impl>(vad_weights, nullptr, config))
{
}

VocalicSplitter::VocalicSplitter(const Kakshya::TensorSet& vad_weights, const Kakshya::TensorSet& phoneme_weights, VocalicSplitterConfig config)
    : m_impl(std::make_unique<Impl>(vad_weights, &phoneme_weights, config))
{
}

VocalicSplitter::~VocalicSplitter() = default;

bool VocalicSplitter::has_phonemes() const
{
    return m_impl->phonemes.has_value();
}

void VocalicSplitter::set_config(const VocalicSplitterConfig& config)
{
    m_impl->config = config;
}

const VocalicSplitterConfig& VocalicSplitter::config() const
{
    return m_impl->config;
}

VocalicSplit VocalicSplitter::split(Kakshya::DynamicSoundStream& take)
{
    const auto samples = take_samples(take);
    return split(samples, static_cast<uint32_t>(take.get_sample_rate()));
}

VocalicSplit VocalicSplitter::split(std::span<const double> samples, uint32_t sample_rate)
{
    const auto t0 = std::chrono::steady_clock::now();
    VocalicSplit out;
    out.sample_rate = sample_rate;
    out.frames = samples.size();
    if (samples.empty() || sample_rate == 0) {
        return out;
    }

    const auto at16k = Kinesis::Discrete::resample(samples, sample_rate, k_network_rate);

    // Speech.
    const auto record = m_impl->segmenter.segment(at16k, segmenter_config(m_impl->config));
    std::vector<SampleRange> speech;
    for (const auto& [a, b] : record.speech) {
        speech.emplace_back(a, b);
    }
    out.speech = rescale(speech, k_network_rate, sample_rate, out.frames);
    out.voiced_fraction = record.voiced_fraction;
    out.f0 = record.f0;
    out.speech_audio = stream_of(samples, out.speech, sample_rate);

    // Vowels and consonants.
    if (m_impl->phonemes) {
        auto& extractor = *m_impl->phonemes;
        extractor.set_config(extractor_config(m_impl->config));
        const auto result = extractor.apply_operation(Datum<std::vector<Kakshya::DataVariant>> { std::vector<Kakshya::DataVariant> { at16k } });

        // Vowels and their labels together, so a range dropped by rescaling drops its label too.
        for (const auto& region : result.data.regions) {
            if (region.start_coordinates.empty() || region.end_coordinates.empty()) {
                continue;
            }
            const SampleRange at16k { region.start_coordinates[0], region.end_coordinates[0] + 1 };
            const auto scaled = rescale(std::span<const SampleRange>(&at16k, 1), k_network_rate, sample_rate, out.frames);
            if (!scaled.empty()) {
                out.vowels.push_back(scaled.front());
                out.vowel_labels.push_back(region.label.value_or(""));
            }
        }
        std::vector<SampleRange> consonants;
        if (const auto* phonemes = result.facets.template get<PhonemeExtraction>()) {
            for (const auto& event : phonemes->events) {
                out.phonemes.emplace_back(HubertPhonemeModel::label(event.phoneme));
                if (!HubertPhonemeModel::is_vowel(event.phoneme) && event.end > event.start) {
                    consonants.emplace_back(event.start, event.end);
                }
            }
        }
        out.consonants = rescale(consonants, k_network_rate, sample_rate, out.frames);
        out.vowel_audio = stream_of(samples, out.vowels, sample_rate);
        out.consonant_audio = stream_of(samples, out.consonants, sample_rate);
        out.has_phonemes = true;
    }

    out.milliseconds = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

std::vector<double> take_samples(Kakshya::DynamicSoundStream& take)
{
    const auto& data = take.get_data();
    const auto* channel = data.empty() ? nullptr : std::get_if<std::vector<double>>(&data[0]);
    if (!channel) {
        return {};
    }
    const uint64_t written = take.get_write_head(0);
    const uint64_t frames = written > 0 ? written : take.get_num_frames();
    const auto n = static_cast<size_t>(std::min<uint64_t>(frames, channel->size()));
    return { channel->begin(), channel->begin() + static_cast<std::ptrdiff_t>(n) };
}

std::vector<SampleRange> rescale(std::span<const SampleRange> ranges, uint32_t from_rate, uint32_t to_rate, uint64_t frames)
{
    std::vector<SampleRange> out;
    if (from_rate == 0) {
        return out;
    }
    const double ratio = static_cast<double>(to_rate) / static_cast<double>(from_rate);
    out.reserve(ranges.size());
    for (const auto& [a, b] : ranges) {
        const auto start = std::min<uint64_t>(frames, static_cast<uint64_t>(std::llround(static_cast<double>(a) * ratio)));
        const auto end = std::min<uint64_t>(frames, static_cast<uint64_t>(std::llround(static_cast<double>(b) * ratio)));
        if (end > start) {
            out.emplace_back(start, end);
        }
    }
    return out;
}

std::vector<double> join(std::span<const double> samples, std::span<const SampleRange> ranges)
{
    std::vector<double> out;
    for (const auto& [a, b] : ranges) {
        const auto start = std::min<size_t>(a, samples.size());
        const auto end = std::min<size_t>(b, samples.size());
        out.insert(out.end(), samples.begin() + static_cast<std::ptrdiff_t>(start), samples.begin() + static_cast<std::ptrdiff_t>(end));
    }
    return out;
}

double seconds_of(std::span<const SampleRange> ranges, uint32_t sample_rate)
{
    if (sample_rate == 0) {
        return 0.0;
    }
    uint64_t frames = 0;
    for (const auto& [a, b] : ranges) {
        frames += b > a ? b - a : 0;
    }
    return static_cast<double>(frames) / sample_rate;
}

} // namespace MayaFlux::Yantra
