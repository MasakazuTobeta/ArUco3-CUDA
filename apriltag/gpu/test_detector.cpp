// SPDX-License-Identifier: Apache-2.0
#include "aruco3cuda/apriltag/gpu/detector.hpp"
#include "aruco3cuda/apriltag_dictionary.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using aruco3cuda::apriltag_gpu::Config;
using aruco3cuda::apriltag_gpu::Detector;

void expect(bool value, const char* detail) {
    if (!value)
        throw std::runtime_error(detail);
}
void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

struct Frame {
    int width_, height_;
    std::vector<std::uint8_t> pixels_;
    std::uint8_t* device_ = nullptr;
    std::size_t pitch_ = 0;
    Frame(int width = 323, int height = 181)
        : width_(width), height_(height), pixels_(width_ * height_, 255) {
        check(cudaMallocPitch(reinterpret_cast<void**>(&device_), &pitch_, width_, height_));
    }
    ~Frame() { cudaFree(device_); }
    void upload() const {
        check(cudaMemcpy2D(device_, pitch_, pixels_.data(), width_, width_, height_,
                           cudaMemcpyHostToDevice));
    }
    void draw(const aruco3cuda::DictionaryTable& table, int id, int rotation, int left, int top,
              int width = 0, int height = 0) {
        const int side = table.marker_size_, cells = side + 2;
        if (!width)
            width = cells * 12;
        if (!height)
            height = cells * 12;
        // Use the independent canonical word and rotate coordinates on the page.
        const auto bits = table.codes_[4 * id];
        for (int r = 0; r < cells; ++r)
            for (int c = 0; c < cells; ++c) {
                int col = c, row = r;
                for (int j = 0; j < rotation; ++j) {
                    const int old = row;
                    row = col;
                    col = cells - 1 - old;
                }
                const bool white = c > 0 && c <= side && r > 0 && r <= side &&
                                   ((bits >> ((r - 1) * side + c - 1)) & 1U);
                for (int y = (row * height + cells - 1) / cells;
                     y < ((row + 1) * height + cells - 1) / cells; ++y)
                    for (int x = (col * width + cells - 1) / cells;
                         x < ((col + 1) * width + cells - 1) / cells; ++x)
                        pixels_[(top + y) * width_ + left + x] = white ? 255 : 0;
            }
    }
};
void partial_border(const aruco3cuda::DictionaryTable& family) {
    Frame image;
    Detector detector(family, image.width_, image.height_);
    // A cable touches just the top-left border. Its endpoint is a misleading
    // directional extremum, while most of the vertical edge is unobstructed.
    std::fill(image.pixels_.begin(), image.pixels_.end(), 255);
    image.draw(family, 17, 2, 28, 32);
    for (int y = 32; y < 47; ++y)
        std::fill_n(image.pixels_.begin() + y * image.width_ + 12, 16, 0);
    for (int y = 0; y < image.height_; ++y)
        for (int x = 0; x < image.width_; ++x) {
            auto& value = image.pixels_[y * image.width_ + x];
            value = (value ? 228 : 12) + (37 * x + 19 * y) % 13 - 6;
        }
    image.upload();
    auto tags = detector.detect(image.device_, image.pitch_, nullptr);
    expect(tags.size() == 1 && tags[0].id_ == 17, "cable on marker border");
    const float corners[] = {123.5F, 127.5F, 27.5F, 127.5F, 27.5F, 31.5F, 123.5F, 31.5F};
    for (int j = 0; j < 8; ++j)
        expect(std::abs(tags[0].corners_[j] - corners[j]) < 1, "refit contaminated corner");
}

void small_tag_recovery(const aruco3cuda::DictionaryTable& family) {
    Frame image;
    Config cfg;
    cfg.decimate_ = 3;
    Detector coarse(family, image.width_, image.height_, cfg);
    cfg.decimate_ = 0;
    Detector adaptive(family, image.width_, image.height_, cfg);
    cfg.max_tags_ = 2;
    Detector bounded(family, image.width_, image.height_, cfg);

    for (int repeat = 0; repeat < 2; ++repeat) {
        image.draw(family, 17, 2, 28, 28, 32, 32);
        image.draw(family, 17, 2, 100, 33, 12, 18);
        image.upload();
        expect(coarse.detect(image.device_, image.pitch_, nullptr).size() == 1,
               "undersampled second marker");
        auto tags = adaptive.detect(image.device_, image.pitch_, nullptr);
        expect(tags.size() == 2 && tags[0].id_ == 17 && tags[1].id_ == 17 &&
                       std::abs(tags[0].corners_[0] - tags[1].corners_[0]) > 40,
               "recover distinct small markers");
        bool overflow = false;
        try {
            (void)bounded.detect(image.device_, image.pitch_, nullptr);
        } catch (const std::overflow_error&) {
            overflow = true;
        }
        expect(overflow, "fine-pass overflow must reject invocation");
        std::fill(image.pixels_.begin(), image.pixels_.end(), 255);
        image.upload();
        expect(adaptive.detect(image.device_, image.pitch_, nullptr).empty(),
               "small-marker and blank replay");
        expect(bounded.detect(image.device_, image.pitch_, nullptr).empty(),
               "recover from fine-pass overflow");
    }
    Frame roi(127, 123);
    Detector cropped(family, roi.width_, roi.height_);
    roi.draw(family, 17, 2, 100, 33, 12, 18);
    roi.upload();
    auto tags = cropped.detect(roi.device_, roi.pitch_, nullptr);
    expect(tags.size() == 1 && tags[0].id_ == 17, "small ROI needs no coarse trigger");
}
void stream_subviews(const aruco3cuda::DictionaryTable& family) {
    struct Stream {
        cudaStream_t value_ = nullptr;
        Stream() { check(cudaStreamCreateWithFlags(&value_, cudaStreamNonBlocking)); }
        ~Stream() { cudaStreamDestroy(value_); }
    } streams[2];
    constexpr int width = 139, height = 121, x0 = 15, y0 = 13;
    Frame parent(329, 173);
    Config cfg;
    cfg.decimate_ = 1;
    Detector detector(family, width, height, cfg);
    std::array<float, 8> expected{};
    for (int pass = 0; pass < 4; ++pass) {
        const auto stream = streams[(pass + pass / 2) % 2].value_;
        // Alternate poisoned surroundings and tag/blank contents at the same pitched subview.
        std::fill(parent.pixels_.begin(), parent.pixels_.end(), pass < 2 ? 0 : 0x9d);
        for (int y = 0; y < height; ++y)
            std::fill_n(parent.pixels_.begin() + (y + y0) * parent.width_ + x0, width, 255);
        if (pass % 2 == 0)
            parent.draw(family, 17, 0, x0 + 1, y0 + 20, 72, 72);
        check(cudaMemcpy2DAsync(parent.device_, parent.pitch_, parent.pixels_.data(), parent.width_,
                                parent.width_, parent.height_, cudaMemcpyHostToDevice, stream));
        const auto tags =
                detector.detect(parent.device_ + y0 * parent.pitch_ + x0, parent.pitch_, stream);
        check(cudaStreamQuery(stream));
        if (pass % 2 == 0) {
            expect(tags.size() == 1 && tags[0].id_ == 17,
                   "unaligned subview with one-pixel margin");
            if (pass == 0) {
                expected = tags[0].corners_;
                const float truth[] = {.5F, 19.5F, 72.5F, 19.5F, 72.5F, 91.5F, .5F, 91.5F};
                for (int j = 0; j < 8; ++j)
                    expect(std::abs(expected[j] - truth[j]) < 1.1F, "subview-local corners");
            } else
                expect(tags[0].corners_ == expected,
                       "corner coordinates depend on subview exterior");
        } else {
            expect(tags.empty(), "tag reappeared on blank subview");
        }
    }
}

void crowded_texture(const aruco3cuda::DictionaryTable& family) {
    Frame image;
    Config cfg;
    cfg.decimate_ = 1;
    cfg.cluster_slots_ = 4096;
    Detector detector(family, image.width_, image.height_, cfg);
    for (int y = 0; y < image.height_; ++y)
        for (int x = 0; x < image.width_; ++x)
            image.pixels_[y * image.width_ + x] = ((x ^ y) & 1) ? 255 : 0;
    image.upload();
    bool rejected = false;
    try {
        (void)detector.detect(image.device_, image.pitch_, nullptr);
    } catch (const std::overflow_error&) {
        rejected = true;
    }
    expect(rejected, "dense checkerboard must reject a saturated cluster table");
    std::fill(image.pixels_.begin(), image.pixels_.end(), 255);
    image.draw(family, 17, 0, 28, 32);
    image.upload();
    auto tags = detector.detect(image.device_, image.pitch_, nullptr);
    expect(tags.size() == 1 && tags[0].id_ == 17, "reuse after textured overflow");
}

void supplemental_candidates(const aruco3cuda::DictionaryTable& family) {
    Frame image;
    Config config;
    config.shared_square_payload_ = true;
    Detector baseline(family, image.width_, image.height_, config);
    config.supplemental_candidates_ = true;
    Detector supplemental(family, image.width_, image.height_, config);

    int recovered = 0;
    // Sweep the phase of a small print relative to the coarse sampling lattice.
    for (int y = 0; y < 3; ++y) {
        for (int x = 0; x < 3; ++x) {
            std::fill(image.pixels_.begin(), image.pixels_.end(), 255);
            image.draw(family, 0, 0, 28 + x, 32 + y, 12, 12);
            image.upload();
            const auto ordinary = baseline.detect(image.device_, image.pitch_, nullptr);
            const auto candidates = supplemental.detect(image.device_, image.pitch_, nullptr);
            expect(candidates.size() >= ordinary.size(), "preserve primary candidate");
            expect(candidates.size() <= 1, "duplicate coarse and supplemental candidate");
            if (candidates.empty())
                continue;
            const auto& tag = candidates.front();
            expect(tag.id_ == 0 && tag.hamming_ <= 2, "supplemental candidate identity");
            expect(std::abs(tag.corners_[0] - (27.5F + x)) < 1.5F &&
                           std::abs(tag.corners_[1] - (31.5F + y)) < 1.5F,
                   "supplemental candidate orientation");
            if (!ordinary.empty())
                expect(ordinary.front().corners_ == tag.corners_, "preserve primary corners");
            else
                ++recovered;
        }
    }
    expect(recovered > 0, "supplemental scan must recover a missing sampling phase");

    std::fill(image.pixels_.begin(), image.pixels_.end(), 255);
    image.upload();
    expect(supplemental.detect(image.device_, image.pitch_, nullptr).empty(),
           "supplemental scan must use the current frame");

    config.decimate_ = 2;
    bool rejected = false;
    try {
        Detector invalid(family, image.width_, image.height_, config);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    expect(rejected, "supplemental scan requires adaptive mode");
}

void video_reacquisition(const aruco3cuda::DictionaryTable& family) {
    Frame image;
    Config config;
    config.decimate_ = 3;
    config.shared_square_payload_ = true;
    Detector ordinary(family, image.width_, image.height_, config);
    config.video_reacquisition_ = true;
    Detector video(family, image.width_, image.height_, config);

    auto present = [&](int id, int x, int y, bool cable, bool second = false) {
        std::fill(image.pixels_.begin(), image.pixels_.end(), 255);
        if (id >= 0)
            image.draw(family, id, 0, x, y, 48, 48);
        if (cable) {
            // A thin cable joins the border near the corner, outside the central
            // edge samples. It changes the cluster extent without obscuring the word.
            for (int row = y; row < y + 2; ++row)
                std::fill_n(image.pixels_.begin() + row * image.width_ + x - 24, 24, 0);
        }
        if (second)
            image.draw(family, id, 0, 220, 52, 48, 48);
        image.upload();
    };
    auto read = [&] { return video.detect(image.device_, image.pitch_, nullptr); };

    present(17, 100, 52, false);
    const auto initial = read();
    expect(initial.size() == 1 && initial.front().id_ == 17, "seed video detector");
    present(17, 102, 53, true);
    expect(ordinary.detect(image.device_, image.pitch_, nullptr).empty(),
           "cable fixture misses ordinary discovery");
    const auto recovered = read();
    expect(recovered.size() == 1 && recovered.front().id_ == 17 && recovered.front().hamming_ == 0,
           "recover the current oriented word");
    const float expected[] = {101.5F, 52.5F, 149.5F, 52.5F, 149.5F, 100.5F, 101.5F, 100.5F};
    for (int coordinate = 0; coordinate < 8; ++coordinate)
        expect(std::abs(recovered.front().corners_[coordinate] - expected[coordinate]) < .75F,
               "reacquire moved corners instead of returning previous coordinates");

    present(17, 102, 53, true, true);
    const auto repeated = read();
    expect(repeated.size() == 2 && repeated[0].id_ == 17 && repeated[1].id_ == 17 &&
                   std::abs(repeated[0].corners_[0] - repeated[1].corners_[0]) > 80.F,
           "preserve a separate ordinary instance of the same ID");

    present(7, 100, 52, false);
    const auto replacement = read();
    expect(replacement.size() == 1 && replacement.front().id_ == 7,
           "replacement must be read from the current image");
    present(-1, 0, 0, false);
    expect(read().empty(), "blank frame must not replay the previous marker");
    present(7, 102, 53, true);
    expect(read().empty(), "blank frame clears the history");

    present(17, 100, 52, false);
    expect(read().size() == 1, "seed history before explicit reset");
    video.reset_history();
    present(17, 102, 53, true);
    expect(read().empty(), "explicit history reset starts a new video");
}

void stationary_video(const aruco3cuda::DictionaryTable& family) {
    Frame image;
    auto present = [&](bool primary, bool faint, std::uint8_t dark = 225) {
        std::fill(image.pixels_.begin(), image.pixels_.end(), 255);
        if (primary)
            image.draw(family, 17, 0, 32, 48);
        if (faint) {
            image.draw(family, 7, 0, 160, 48);
            for (int y = 48; y < 144; ++y)
                for (int x = 160; x < 256; ++x) {
                    auto& pixel = image.pixels_[y * image.width_ + x];
                    pixel = std::max(dark, pixel);
                }
        }
        image.upload();
    };
    auto read = [&](Detector& detector) {
        return detector.detect(image.device_, image.pitch_, nullptr);
    };
    Config config;
    config.shared_square_payload_ = true;
    config.video_full_search_interval_ = 2;
    auto rejects = [&](Config invalid) {
        try {
            Detector detector(family, image.width_, image.height_, invalid);
            return false;
        } catch (const std::invalid_argument&) {
            return true;
        }
    };
    expect(rejects(config), "stationary search requires reacquisition");
    config.video_reacquisition_ = true;
    auto invalid = config;
    invalid.video_full_search_interval_ = 0;
    expect(rejects(invalid), "stationary search requires a positive interval");
    invalid = config;
    invalid.video_max_pixel_delta_ = 256;
    expect(rejects(invalid), "stationary delta must be a grayscale difference");

    Detector exact(family, image.width_, image.height_, config);
    config.video_max_pixel_delta_ = 30;
    Detector tolerant(family, image.width_, image.height_, config);
    present(true, false);
    expect(read(tolerant).size() == 1, "stationary mode starts with full discovery");
    present(true, true);
    const auto skipped = read(tolerant);
    expect(skipped.size() == 1 && skipped.front().id_ == 17, "bounded delta skips discovery");
    const auto refreshed = read(tolerant);
    expect(refreshed.size() == 2 && refreshed[0].id_ == 7 && refreshed[1].id_ == 17,
           "periodic full search detects the previously skipped marker");

    present(true, false);
    const auto initial = read(exact);
    const auto repeated = read(exact);
    expect(initial.size() == 1 && repeated.size() == 1 &&
                   initial[0].corners_ == repeated[0].corners_ &&
                   initial[0].hamming_ == repeated[0].hamming_,
           "exact stationary geometry and Hamming distance agree");
    exact.reset_history();
    expect(read(exact).size() == 1, "seed exact search after reset");
    present(true, true);
    expect(read(exact).size() == 2, "exact probe discovers a low-contrast change immediately");

    exact.reset_history();
    present(true, false);
    for (int y = 72; y < 84; ++y)
        for (int x = 56; x < 68; ++x) {
            auto& pixel = image.pixels_[y * image.width_ + x];
            pixel = 255 - pixel;
        }
    image.upload();
    const auto corrected = read(exact);
    const auto identical = read(exact);
    expect(corrected.size() == 1 && corrected[0].id_ == 17 && corrected[0].hamming_ == 1 &&
                   identical.size() == 1 && identical[0].id_ == corrected[0].id_ &&
                   identical[0].hamming_ == corrected[0].hamming_ &&
                   identical[0].corners_ == corrected[0].corners_,
           "identical pixels retain a corrected word and its corners");

    tolerant.reset_history();
    present(false, false);
    expect(read(tolerant).empty() && read(tolerant).empty(), "ordinary then stationary blank");
    tolerant.reset_history();
    expect(read(tolerant).empty(), "seed blank reference");
    present(false, true);
    expect(read(tolerant).size() == 1, "an empty reference requires pixel equality");
    present(false, false);
    expect(read(tolerant).empty(), "current verification rejects a vanished marker");

    present(true, false);
    expect(read(tolerant).size() == 1, "reseed stationary history before reset");
    tolerant.reset_history();
    present(true, true);
    expect(read(tolerant).size() == 2, "reset discards the stationary reference and cadence");

    config.video_full_search_interval_ = 4;
    config.video_max_pixel_delta_ = 20;
    Detector drift(family, image.width_, image.height_, config);
    present(true, false);
    expect(read(drift).size() == 1, "seed the full-search reference");
    present(true, true, 240);
    expect(read(drift).size() == 1, "first dim change stays within tolerance");
    present(true, true);
    expect(read(drift).size() == 2, "change accumulates against the last full search");
}

void changed_region_video(const aruco3cuda::DictionaryTable& family) {
    using aruco3cuda::apriltag_gpu::SearchPath;
    Frame image(960, 600);
    Config config;
    config.shared_square_payload_ = true;
    config.video_reacquisition_ = true;
    config.video_full_search_interval_ = 5;
    config.video_region_max_area_fraction_ = .18;
    config.video_region_padding_px_ = 48;
    Detector detector(family, image.width_, image.height_, config);
    auto present = [&](int x, int separated_x = 0) {
        std::fill(image.pixels_.begin(), image.pixels_.end(), 255);
        image.draw(family, 17, 0, 60, 60, 72, 72);
        image.draw(family, 7, 0, 770, 420, 72, 72);
        if (x >= 0)
            image.draw(family, 23, 0, x, 248, 72, 72);
        if (separated_x) {
            image.draw(family, 33, 0, 250, 190, 72, 72);
            image.draw(family, 39, 0, separated_x, 410, 72, 72);
        }
        image.upload();
    };
    int frame = 0;
    auto read = [&](SearchPath expected) {
        ++frame;
        SearchPath actual;
        auto tags = detector.detect(image.device_, image.pitch_, nullptr, &actual);
        if (actual != expected)
            throw std::runtime_error("unexpected search path on changed-region frame " +
                                     std::to_string(frame));
        return tags;
    };
    present(-1);
    const auto initial = read(SearchPath::kFull);
    expect(initial.size() == 2, "changed-region mode starts with full discovery");
    present(430);
    const auto introduced = read(SearchPath::kChangedRegion);
    expect(introduced.size() == 3 && introduced.back().id_ == 23 &&
                   std::abs(introduced.back().corners_[0] - 429.5F) < 1,
           "discover a new tag in global crop coordinates");
    expect(introduced[0].corners_ == initial[0].corners_ &&
                   introduced[1].corners_ == initial[1].corners_,
           "preserve unaffected prior detections outside the crop");
    present(436);
    const auto moved = read(SearchPath::kChangedRegion);
    expect(moved.size() == 3 && moved.back().id_ == 23 &&
                   std::abs(moved.back().corners_[0] - 435.5F) < 1,
           "replace the moved tag's old coordinates within the crop");
    present(-1);
    expect(read(SearchPath::kFull).size() == 2,
           "a missing and unverified prior tag requests full discovery");
    for (int i = 0; i < 4; ++i)
        expect(read(SearchPath::kStationary).size() == 2, "commit changed pixels to the reference");
    expect(read(SearchPath::kFull).size() == 2, "regional searches obey full refresh cadence");
    present(-1, 590);
    const auto separated = read(SearchPath::kChangedRegion);
    expect(separated.size() == 4 && separated[2].id_ == 33 && separated[3].id_ == 39,
           "detect new tags in separated bounded crops");
    present(-1, 620);
    expect(read(SearchPath::kFull).size() == 4,
           "preserve a prior tag at an artificial crop border");

    // The width of this contrast change exceeds the combined crop area budget.
    for (int y = 270; y < 440; ++y)
        std::fill_n(image.pixels_.begin() + y * image.width_ + 20, 860, 190);
    image.upload();
    (void)read(SearchPath::kFull);
    detector.reset_history();
    (void)read(SearchPath::kFull);

    config.video_max_pixel_delta_ = 1;
    bool rejected = false;
    try {
        Detector invalid(family, image.width_, image.height_, config);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    expect(rejected, "regional search requires exact frame comparison");
}

void motion_region_video(const aruco3cuda::DictionaryTable& family) {
    using aruco3cuda::apriltag_gpu::SearchPath;
    Frame image(960, 600);
    Config config;
    config.decimate_ = 1;
    config.min_contrast_ = 20;
    config.shared_square_payload_ = true;
    config.video_reacquisition_ = true;
    config.video_full_search_interval_ = 8;
    config.video_region_max_area_fraction_ = .25;
    config.video_region_padding_px_ = 48;
    config.video_motion_search_radius_px_ = 24;
    Detector detector(family, image.width_, image.height_, config);
    for (int y = 0; y < image.height_; ++y) {
        for (int x = 0; x < image.width_; ++x) {
            const auto bx = static_cast<std::uint32_t>(x / 7 + 1);
            const auto by = static_cast<std::uint32_t>(y / 5 + 1);
            const auto mixed = (bx * 0x952d1f17U) ^ (by * 0x67db1407U) ^ (bx * by * 0x93ca5137U);
            image.pixels_[y * image.width_ + x] = 235 + ((mixed >> 24) & 15U);
        }
    }
    image.draw(family, 17, 0, 260, 130, 72, 72);
    image.draw(family, 7, 3, 610, 360, 72, 72);
    const auto reference = image.pixels_;
    auto present = [&](int shift_x, int shift_y, bool entrant = false) {
        std::fill(image.pixels_.begin(), image.pixels_.end(), 255);
        for (int y = 0; y < image.height_; ++y) {
            for (int x = 0; x < image.width_; ++x) {
                const int before_x = x - shift_x, before_y = y - shift_y;
                if (before_x >= 0 && before_x < image.width_ && before_y >= 0 &&
                    before_y < image.height_)
                    image.pixels_[y * image.width_ + x] =
                            reference[before_y * image.width_ + before_x];
            }
        }
        if (entrant)
            image.draw(family, 33, 0, 4, 270, 16, 16);
        image.upload();
    };
    int frame = 0;
    auto read = [&](SearchPath expected) {
        ++frame;
        SearchPath actual;
        auto tags = detector.detect(image.device_, image.pitch_, nullptr, &actual);
        if (actual != expected)
            throw std::runtime_error("unexpected search path on motion-region frame " +
                                     std::to_string(frame));
        return tags;
    };
    present(0, 0);
    const auto initial = read(SearchPath::kFull);
    expect(initial.size() == 2, "seed translation with two known tags");
    present(24, 0);
    const auto translated = read(SearchPath::kMotionRegion);
    expect(translated.size() == initial.size(), "retain both current-image verified guides");
    for (std::size_t i = 0; i < initial.size(); ++i) {
        expect(translated[i].id_ == initial[i].id_, "retain identities after translation");
        for (int c = 0; c < 8; ++c)
            expect(std::abs(translated[i].corners_[c] - initial[i].corners_[c] -
                            (c % 2 == 0 ? 24 : 0)) < .75F,
                   "publish refined corners in the translated frame");
    }
    expect(read(SearchPath::kStationary).size() == initial.size(),
           "translated pixels replace the reference");
    present(5, 12);
    expect(read(SearchPath::kFull).size() == initial.size(),
           "two exposed sides can require full discovery");

    detector.reset_history();
    present(0, 0);
    (void)read(SearchPath::kFull);
    present(24, 0, true);
    const auto entrant = read(SearchPath::kMotionRegion);
    expect(entrant.size() == 3 && entrant.back().id_ == 33 &&
                   std::abs(entrant.back().corners_[0] - 3.5F) < .75F,
           "discover a new tag in the exposed area");
    present(0, 0);
    expect(read(SearchPath::kFull).size() == initial.size(),
           "missing shifted history requests a fresh full search");

    config.video_motion_confidence_.min_improvement_levels_ = 255.F;
    Detector strict(family, image.width_, image.height_, config);
    present(0, 0);
    (void)strict.detect(image.device_, image.pitch_, nullptr);
    present(24, 0);
    SearchPath path;
    const auto strict_tags = strict.detect(image.device_, image.pitch_, nullptr, &path);
    expect(path == SearchPath::kFull && strict_tags.size() == initial.size(),
           "configured motion confidence can require full discovery");

    config.video_motion_search_radius_px_ = 33;
    bool rejected = false;
    try {
        Detector invalid(family, image.width_, image.height_, config);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    expect(rejected, "motion search radius is bounded");
}

void exercise(const char* name, bool shared_square_payload) {
    auto* family = aruco3cuda::find_apriltag_dictionary(name);
    expect(family != nullptr, "missing family");
    Frame image;
    Config cfg;
    cfg.shared_square_payload_ = shared_square_payload;
    Detector detector(*family, image.width_, image.height_, cfg);
    image.upload();
    expect(detector.detect(image.device_, image.pitch_, nullptr).empty(), "blank image");
    for (int turn = 0; turn < 4; ++turn) {
        image.draw(*family, 7, turn, 28, 32);
        image.draw(*family, 7, turn, 183, 32);
        image.upload();
        auto tags = detector.detect(image.device_, image.pitch_, nullptr);
        expect(tags.size() == 2, "retain both separated instances of same ID");
        bool found[2] = {false, false};
        for (const auto& tag : tags) {
            expect(tag.id_ == 7 && tag.hamming_ == 0, "identity and Hamming distance");
            const int right = tag.corners_[0] > 150;
            expect(!found[right], "duplicate tag");
            found[right] = true;
            const int left = right ? 183 : 28, side = 12 * (family->marker_size_ + 2);
            const int x[4] = {left, left + side, left + side, left},
                      y[4] = {32, 32, 32 + side, 32 + side};
            for (int j = 0; j < 4; ++j) {
                const int k = (turn + j) % 4;
                expect(std::abs(tag.corners_[2 * j] - (x[k] - .5F)) < 1.1F &&
                               std::abs(tag.corners_[2 * j + 1] - (y[k] - .5F)) < 1.1F,
                       "canonical corners");
            }
        }
    }
    cfg.max_tags_ = 1;
    Detector bounded(*family, image.width_, image.height_, cfg);
    bool overflow = false;
    try {
        (void)bounded.detect(image.device_, image.pitch_, nullptr);
    } catch (const std::overflow_error&) {
        overflow = true;
    }
    expect(overflow, "marker overflow must reject invocation");
    cfg.max_tags_ = 1024;
    cfg.cluster_slots_ = 1;
    Detector crowded(*family, image.width_, image.height_, cfg);
    overflow = false;
    try {
        (void)crowded.detect(image.device_, image.pitch_, nullptr);
    } catch (const std::overflow_error&) {
        overflow = true;
    }
    expect(overflow, "cluster overflow must reject invocation");
    std::fill(image.pixels_.begin(), image.pixels_.end(), 255);
    image.upload();
    expect(bounded.detect(image.device_, image.pitch_, nullptr).empty(), "recover after overflow");
    bool invalid = false;
    try {
        (void)detector.detect(image.device_, image.width_ - 1, nullptr);
    } catch (const std::invalid_argument&) {
        invalid = true;
    }
    expect(invalid, "invalid pitch must be rejected");
    invalid = false;
    try {
        (void)detector.detect(image.device_, std::numeric_limits<std::size_t>::max(), nullptr);
    } catch (const std::invalid_argument&) {
        invalid = true;
    }
    expect(invalid, "pitch multiplication overflow must be rejected");
    invalid = false;
    try {
        cfg.cluster_slots_ = 7;
        Detector malformed(*family, image.width_, image.height_, cfg);
    } catch (const std::invalid_argument&) {
        invalid = true;
    }
    expect(invalid, "cluster table requires power-of-two capacity");
}
}  // namespace
int main() {
    try {
        int count = 0;
        auto status = cudaGetDeviceCount(&count);
        if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
            (status == cudaSuccess && !count))
            return 77;
        check(status);
        for (auto name : {"DICT_APRILTAG_16h5", "DICT_APRILTAG_25h9", "DICT_APRILTAG_36h10",
                          "DICT_APRILTAG_36h11"}) {
            exercise(name, false);
            exercise(name, true);
        }
        const auto& family = *aruco3cuda::find_apriltag_dictionary("DICT_APRILTAG_36h11");
        stream_subviews(family);
        crowded_texture(family);
        partial_border(family);
        small_tag_recovery(family);
        supplemental_candidates(family);
        video_reacquisition(family);
        stationary_video(family);
        changed_region_video(family);
        motion_region_video(family);
        std::cout << "All four square families passed rotation, strided input, repeated ID, "
                     "overflow and replay checks.\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
