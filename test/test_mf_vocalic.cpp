#include "VocalicSplitter.hpp"

#include <MayaFlux/Buffers/BufferManager.hpp>
#include <MayaFlux/Kriya/BufferPipeline.hpp>
#include <MayaFlux/Vruta/Scheduler.hpp>

#include <cmath>
#include <cstdio>
#include <numbers>

using namespace MayaFlux;

/**
 * Offline tests: no audio device, no GPU. The split itself (SpeechSegmenter on
 * the GPU) is checked in the engine by R261107. Here: a take from Kriya::record
 * is whole and read up to its write head, and the ranges and the join that turn
 * the network's intervals into the speech are right.
 */

namespace {

int failures = 0;

void check(bool ok, const char* what)
{
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) {
        ++failures;
    }
}

constexpr uint32_t k_rate = 48000;
constexpr uint32_t k_block = 512;

double sine_at(uint64_t n)
{
    return 0.5 * std::sin(2.0 * std::numbers::pi * 440.0 * static_cast<double>(n) / k_rate);
}

struct Rig {
    std::shared_ptr<Buffers::BufferManager> manager = std::make_shared<Buffers::BufferManager>(2, 1, k_rate, k_block);
    std::shared_ptr<Vruta::TaskScheduler> scheduler = std::make_shared<Vruta::TaskScheduler>(k_rate);
    uint64_t phase = 0;

    // One audio cycle the way the engine runs it: input first, then pipeline tasks.
    void cycle()
    {
        std::vector<double> b(k_block);
        for (auto& x : b) {
            x = sine_at(phase++);
        }
        manager->process_input(b.data(), 1, k_block);
        scheduler->process_buffer_cycle_tasks();
    }
};

/// Largest difference from the sine, at the best whole-block offset (a take may start a cycle late).
double sine_error(std::span<const double> x)
{
    double best = 1e9;
    for (uint64_t offset = 0; offset <= 2 * k_block; offset += k_block) {
        double err = 0.0;
        for (uint64_t n = 0; n < x.size(); ++n) {
            err = std::max(err, std::abs(x[n] - sine_at(n + offset)));
        }
        best = std::min(best, err);
    }
    return best;
}

void test_record_take()
{
    Rig rig;
    auto take = std::make_shared<Kakshya::DynamicSoundStream>(k_rate, 1);
    constexpr uint64_t cycles = 24;
    auto [pipeline, listener] = Kriya::record(rig.scheduler, rig.manager, take, 0, cycles);
    check(pipeline && listener, "record starts a take");
    if (!pipeline) {
        return;
    }
    for (int i = 0; i < 100 && pipeline->is_running(); ++i) {
        rig.cycle();
    }
    check(!pipeline->is_running(), "the take ends after its cycles");

    const auto samples = Yantra::take_samples(*take);
    std::printf("      read %zu, allocated %llu (expected %llu)\n", samples.size(),
        static_cast<unsigned long long>(take->get_num_frames()), static_cast<unsigned long long>(cycles * k_block));
    check(samples.size() == cycles * k_block, "take_samples reads up to the write head, not the allocated size");
    const double err = sine_error(samples);
    std::printf("      max error %.2e\n", err);
    check(err < 1e-9, "the take holds the sine without gaps or repeats");

    // A second take through the same listener, ended by hand as a record toggle does.
    auto second = std::make_shared<Kakshya::DynamicSoundStream>(k_rate, 1);
    auto again = Kriya::record_into(rig.scheduler, rig.manager, second, listener, 0, 0);
    check(again != nullptr, "record_into starts a second take");
    if (!again) {
        return;
    }
    for (int i = 0; i < 10; ++i) {
        rig.cycle();
    }
    again->end();
    rig.cycle();
    check(!again->is_running(), "end() stops the take");
    const auto kept = Yantra::take_samples(*second).size();
    std::printf("      stopped take: %zu frames\n", kept);
    check(kept >= 9 * k_block && kept <= 11 * k_block, "the stopped take holds the blocks before end()");
}

void test_take_samples_of_a_written_stream()
{
    // A stream filled by write_frames, as the speech audio is: read to its length.
    std::vector<double> x(1000);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<double>(i);
    }
    Kakshya::DynamicSoundStream stream(k_rate, 1);
    stream.write_frames(std::vector<std::span<const double>> { x }, 0);
    const auto read = Yantra::take_samples(stream);
    std::printf("      written 1000, read %zu, num_frames %llu, write head %llu\n", read.size(),
        static_cast<unsigned long long>(stream.get_num_frames()), static_cast<unsigned long long>(stream.get_write_head(0)));
    check(read.size() >= 1000 && read[999] == 999.0 && read[0] == 0.0, "a written stream reads back what was written");
}

void test_rescale()
{
    // Network intervals at 16 kHz onto a 48 kHz take of 3 s.
    const std::vector<Yantra::SampleRange> at16k { { 0, 16000 }, { 20000, 24000 }, { 47000, 60000 }, { 50000, 50000 } };
    const auto at48k = Yantra::rescale(at16k, 16000, 48000, 3 * 48000);
    check(at48k.size() == 3, "an empty range is dropped");
    check(at48k.size() == 3 && at48k[0] == Yantra::SampleRange { 0, 48000 } && at48k[1] == Yantra::SampleRange { 60000, 72000 },
        "ranges scale by the rate ratio");
    check(at48k.size() == 3 && at48k[2] == Yantra::SampleRange { 141000, 144000 }, "a range past the end is clamped to the take");
}

void test_join()
{
    std::vector<double> x(10);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<double>(i);
    }
    const std::vector<Yantra::SampleRange> ranges { { 1, 3 }, { 5, 6 }, { 8, 20 } };
    const auto joined = Yantra::join(x, ranges);
    const std::vector<double> want { 1, 2, 5, 8, 9 };
    check(joined == want, "join keeps the samples inside the ranges, in order, clamped to the input");
}

} // namespace

int main()
{
    test_record_take();
    test_take_samples_of_a_written_stream();
    test_rescale();
    test_join();

    std::printf("\n%s (%d failed)\n", failures == 0 ? "all passed" : "FAILED", failures);
    return failures == 0 ? 0 : 1;
}
