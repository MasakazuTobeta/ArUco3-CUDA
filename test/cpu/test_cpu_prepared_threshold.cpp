// SPDX-License-Identifier: Apache-2.0
#include <limits>
#include <opencv2/imgproc.hpp>
#include "cpu_detector.hpp"
#include "cpu_prepared_test_support.hpp"
#include "cpu_prepared_threshold.hpp"
using namespace aruco3cuda;
using namespace aruco3cuda::cpu;
using namespace aruco3cuda::cpu::detail;
namespace {
struct Fixture {
    CpuOptions options_;
    DetectorConfig config_ = DetectorConfig::opencv_defaults();
    PreparedContourWorkspaces windows_;
    std::vector<cv::Mat> outputs_;
    PreparedThresholdWorkspace adapter_;
    explicit Fixture(std::size_t count)
        : windows_(count), adapter_(&windows_, &options_, &config_, &outputs_) {
        this->options_.prepared_threshold_masks_ = true;
    }
};
struct Quads {
    std::vector<std::vector<cv::Point2f>> corners_;
    std::vector<std::vector<cv::Point>> contours_;
};
std::vector<cv::Mat> expected_planes(const cv::Mat& gray, const std::vector<int>& sides,
                                     double constant) {
    std::vector<cv::Mat> result(sides.size());
    for (std::size_t i = 0; i < sides.size(); ++i)
        cv::adaptiveThreshold(gray, result[i], 255, cv::ADAPTIVE_THRESH_MEAN_C,
                              cv::THRESH_BINARY_INV, sides[i] | 1, constant);
    return result;
}
void compare_planes(Fixture& fixture, const std::vector<cv::Mat>& expected, bool prepared) {
    prepared_test::check(fixture.outputs_.size() == expected.size(), "all output planes present");
    for (std::size_t i = 0; i < expected.size(); ++i) {
        prepared_test::same_image(fixture.outputs_[i], expected[i], "threshold pixels exact");
        if (prepared) {
            prepared_test::zero_guard(fixture.outputs_[i]);
            prepared_test::check(
                    fixture.outputs_[i].step[0] > std::size_t(fixture.outputs_[i].cols),
                    "prepared output keeps strided header");
        }
    }
}
std::vector<Quads> extract(Fixture& fixture, const std::vector<cv::Mat>& expected) {
    std::vector<Quads> actual(expected.size());
    cv::parallel_for_(cv::Range(0, static_cast<int>(expected.size())), [&](const cv::Range& range) {
        for (int i = range.start; i < range.end; ++i)
            fixture.windows_[i].append(fixture.outputs_[i], fixture.config_, actual[i].corners_,
                                       actual[i].contours_);
    });
    return actual;
}
void route_proof(const cv::Mat& output, const cv::Mat& expected, bool prepared) {
    if (prepared) {
        if (cv::countNonZero(expected) > 0) {
            prepared_test::check(cv::norm(output, expected, cv::NORM_INF) > 0,
                                 "explicit prepared scan mutates its own published view");
        }
    } else {
        prepared_test::same_image(output, expected,
                                  "generic append preserves borrowed threshold mask");
    }
}
void compare_quads(Fixture& fixture, const std::vector<cv::Mat>& expected,
                   const std::vector<Quads>& actual, bool prepared) {
    for (std::size_t i = 0; i < expected.size(); ++i) {
        ContourWorkspace oracle;
        Quads result;
        oracle.append(expected[i], fixture.config_, result.corners_, result.contours_);
        prepared_test::check(result.corners_ == actual[i].corners_,
                             "ordered filtered quads match generic");
        prepared_test::check(result.contours_ == actual[i].contours_,
                             "ordered full filtered paths match generic");
        if (prepared)
            prepared_test::zero_guard(fixture.outputs_[i]);
        route_proof(fixture.outputs_[i], expected[i], prepared);
    }
}
void threshold_case(const cv::Mat& gray, const std::vector<int>& sides, double constant,
                    std::size_t budget, int threads, bool enabled) {
    cv::setNumThreads(threads);
    Fixture fixture(sides.size());
    fixture.options_.prepared_threshold_masks_ = enabled;
    const cv::Mat before = gray.clone();
    const auto expected = expected_planes(gray, sides, constant);
    fixture.adapter_.apply(gray, sides, constant, &fixture.outputs_, 0, budget);
    compare_planes(fixture, expected, enabled);
    compare_quads(fixture, expected, extract(fixture, expected), enabled);
    prepared_test::same_image(gray, before, "borrowed Gray input unchanged");
    fixture.adapter_.invalidate();
    if (enabled)
        for (const cv::Mat& output : fixture.outputs_)
            prepared_test::check(output.empty(), "frame invalidation detaches prepared alias");
}
void threshold_matrix() {
    const cv::Mat gray = prepared_test::random_roi({65, 47}, 7123);
    const std::vector<std::vector<int>> sides{{3, 13, 23}, {4, 14, 24}, {3, 129}, {4096}, {}};
    for (const int threads : {1, 2, 4})
        for (const auto& windows : sides)
            for (const std::size_t budget :
                 {std::size_t{0}, std::size_t{1}, std::size_t{2 * 1024 * 1024},
                  std::numeric_limits<std::size_t>::max()})
                threshold_case(gray, windows, 7, budget, threads, true);
}
void default_and_stripes() {
    for (const int threads : {1, 2, 4}) {
        threshold_case(prepared_test::random_roi({3841, 129}, 8123), {3, 13, 23}, 7,
                       2 * 1024 * 1024, threads, true);
        threshold_case(prepared_test::random_roi({127, 93}, 123), {3, 13, 23}, -3.7, 0, threads,
                       false);
        threshold_case(prepared_test::random_roi({1, 1}, 19), {3, 13, 23}, 2.4, 1, threads, true);
    }
}
void changing_frames() {
    Fixture fixture(3);
    const std::vector<int> sides{3, 13, 23};
    for (const int threads : {1, 2, 4}) {
        cv::setNumThreads(threads);
        for (const cv::Size size :
             std::vector<cv::Size>{{1, 1}, {16, 13}, {641, 241}, {65, 47}, {641, 241}}) {
            const cv::Mat gray = prepared_test::random_roi(size, 900 + size.width);
            const auto expected = expected_planes(gray, sides, 7);
            for (auto& window : fixture.windows_)
                window.prepare_mask(size).pixels_.setTo(37);
            fixture.adapter_.apply(gray, sides, 7, &fixture.outputs_, 0, 2 * 1024 * 1024);
            compare_planes(fixture, expected, true);
            compare_quads(fixture, expected, extract(fixture, expected), true);
            fixture.adapter_.invalidate();
        }
    }
}
void switching_routes() {
    Fixture fixture(3);
    const auto gray = prepared_test::random_roi({129, 95}, 731);
    const std::vector<int> sides{3, 13, 23};
    const auto expected = expected_planes(gray, sides, 7);
    for (const bool enabled : {true, false, true, false, true}) {
        fixture.options_.prepared_threshold_masks_ = enabled;
        fixture.adapter_.apply(gray, sides, 7, &fixture.outputs_);
        compare_planes(fixture, expected, enabled);
        compare_quads(fixture, expected, extract(fixture, expected), enabled);
    }
    fixture.options_.simple_contours_ = true;
    fixture.adapter_.apply(gray, sides, 7, &fixture.outputs_);
    compare_planes(fixture, expected, false);
    fixture.options_.simple_contours_ = false;
    fixture.config_.use_aruco3_detection_ = true;
    fixture.adapter_.apply(gray, sides, 7, &fixture.outputs_);
    compare_planes(fixture, expected, false);
    fixture.config_.use_aruco3_detection_ = false;
    fixture.windows_.resize(2);
    fixture.adapter_.apply(gray, sides, 7, &fixture.outputs_);
    compare_planes(fixture, expected, false);
}
void failures() {
    Fixture fixture(3);
    const auto gray = prepared_test::random_roi({97, 71}, 812);
    const std::vector<int> sides{3, 13, 23};
    fixture.adapter_.apply(gray, sides, 7, &fixture.outputs_);
    prepared_test::expect_cv_error(
            [&] { fixture.adapter_.apply(gray, {3, 2, 23}, 7, &fixture.outputs_); },
            "invalid window rollback");
    for (const auto& out : fixture.outputs_)
        prepared_test::check(out.empty(), "failure detaches partial center aliases");
    prepared_test::expect_cv_error(
            [&] {
                fixture.adapter_.apply(gray, sides, std::numeric_limits<double>::quiet_NaN(),
                                       &fixture.outputs_);
            },
            "invalid constant rollback");
    std::vector<cv::Mat> foreign;
    prepared_test::expect_cv_error([&] { fixture.adapter_.apply(gray, sides, 7, &foreign); },
                                   "unregistered output vector rejected");
    fixture.adapter_.apply(gray, sides, 7, &fixture.outputs_);
    const auto expected = expected_planes(gray, sides, 7);
    compare_planes(fixture, expected, true);
    compare_quads(fixture, expected, extract(fixture, expected), true);
}
void frame_guard() {
    Fixture fixture(3);
    const auto gray = prepared_test::random_roi({129, 95}, 914);
    const std::vector<int> sides{3, 13, 23};
    bool threw = false;
    try {
        PreparedMaskFrameGuard guard(fixture.adapter_);
        fixture.adapter_.apply(gray, sides, 7, &fixture.outputs_);
        throw std::runtime_error("after publication");
    } catch (const std::runtime_error&) {
        threw = true;
    }
    prepared_test::check(threw, "injected post-publication exception");
    for (const auto& out : fixture.outputs_)
        prepared_test::check(out.empty(), "post-publication unwind detaches header");
    fixture.adapter_.apply(gray, sides, 7, &fixture.outputs_);
    const auto expected = expected_planes(gray, sides, 7);
    compare_quads(fixture, expected, extract(fixture, expected), true);
}
void input_aliases() {
    Fixture fixture(3);
    const std::vector<int> sides{3, 13, 23};
    auto write = fixture.windows_[0].prepare_mask({97, 73});
    cv::RNG rng(901);
    rng.fill(write.pixels_, cv::RNG::UNIFORM, 0, 256);
    const cv::Mat before = write.pixels_.clone();
    const auto expected = expected_planes(write.pixels_, sides, 7);
    fixture.adapter_.apply(write.pixels_, sides, 7, &fixture.outputs_);
    compare_planes(fixture, expected, true);
    compare_quads(fixture, expected, extract(fixture, expected), true);
    prepared_test::same_image(write.pixels_, before, "borrowed old center Gray preserved");
    fixture.adapter_.invalidate();
    fixture.options_.prepared_threshold_masks_ = false;
    fixture.outputs_.resize(3);
    fixture.outputs_[0] = before.clone();
    const auto alias_expected = expected_planes(fixture.outputs_[0], sides, 7);
    fixture.adapter_.apply(fixture.outputs_[0], sides, 7, &fixture.outputs_);
    compare_planes(fixture, alias_expected, false);
}
class FailingAllocator final : public cv::MatAllocator {
public:
    FailingAllocator(cv::MatAllocator* original, std::size_t fail_at)
        : original_(original), remaining_(fail_at) {}
    cv::UMatData* allocate(int dims, const int* sizes, int type, void* data, std::size_t* step,
                           cv::AccessFlag flags, cv::UMatUsageFlags usage) const override {
        if (--this->remaining_ == 0)
            CV_Error(cv::Error::StsNoMem, "deliberate producer allocation failure");
        return this->original_->allocate(dims, sizes, type, data, step, flags, usage);
    }
    bool allocate(cv::UMatData* data, cv::AccessFlag flags,
                  cv::UMatUsageFlags usage) const override {
        return this->original_->allocate(data, flags, usage);
    }
    void deallocate(cv::UMatData* data) const override { this->original_->deallocate(data); }

private:
    cv::MatAllocator* original_;
    mutable std::size_t remaining_;
};
class AllocationFailureScope {
public:
    AllocationFailureScope()
        : original_(cv::Mat::getDefaultAllocator()), allocator_(this->original_, 2) {
        cv::Mat::setDefaultAllocator(&this->allocator_);
    }
    ~AllocationFailureScope() { cv::Mat::setDefaultAllocator(this->original_); }

private:
    cv::MatAllocator* original_;
    FailingAllocator allocator_;
};
void allocation_failure() {
    cv::setNumThreads(1);
    Fixture fixture(3);
    const auto gray = prepared_test::random_roi({83, 61}, 1902);
    {
        AllocationFailureScope fail;
        prepared_test::expect_cv_error(
                [&] { fixture.adapter_.apply(gray, {3, 13, 23}, 7, &fixture.outputs_); },
                "partial producer allocation rollback");
    }
    for (const auto& out : fixture.outputs_)
        prepared_test::check(out.empty(), "partial allocation drops every bound header");
    fixture.adapter_.apply(gray, {3, 13, 23}, 7, &fixture.outputs_);
    const auto expected = expected_planes(gray, {3, 13, 23}, 7);
    compare_planes(fixture, expected, true);
    compare_quads(fixture, expected, extract(fixture, expected), true);
}
void standalone_original() {
    ThresholdWorkspace original;
    const cv::Mat gray = prepared_test::random_roi({129, 97}, 1093);
    const auto expected = expected_planes(gray, {3, 13, 23}, 7);
    std::vector<cv::Mat> output;
    original.apply(gray, {3, 13, 23}, 7, &output, 0, 2 * 1024 * 1024);
    for (std::size_t i = 0; i < output.size(); ++i)
        prepared_test::same_image(output[i], expected[i], "original standalone route");
    output[0] = gray.clone();
    const auto alias_expected = expected_planes(output[0], {3, 13, 23}, 7);
    original.apply(output[0], {3, 13, 23}, 7, &output, 0, 0);
    for (std::size_t i = 0; i < output.size(); ++i)
        prepared_test::same_image(output[i], alias_expected[i],
                                  "original standalone input/output alias");
}
void wrapper_move() {
    PreparedContourWorkspace source;
    const cv::Mat gray = prepared_test::random_roi({97, 73}, 118);
    auto write = source.prepare_mask(gray.size());
    cv::threshold(gray, write.pixels_, 127, 255, cv::THRESH_BINARY);
    const cv::Mat before = write.pixels_.clone();
    source.publish_mask(write);
    PreparedContourWorkspace destination = std::move(source);
    Quads actual, expected;
    ContourWorkspace oracle;
    oracle.append(before, DetectorConfig::opencv_defaults(), expected.corners_, expected.contours_);
    destination.append(write.pixels_, DetectorConfig::opencv_defaults(), actual.corners_,
                       actual.contours_);
    prepared_test::check(
            actual.corners_ == expected.corners_ && actual.contours_ == expected.contours_,
            "moved wrapper invalidates prepared route and uses generic exact fallback");
    prepared_test::same_image(write.pixels_, before, "moved wrapper generic input preserved");
    source = std::move(destination);
    source.invalidate();
}
}  // namespace

namespace {
using aruco3cuda::cpu::prepared_test::PreparedMaskTest;
TEST_F(PreparedMaskTest, threshold_matrix) {
    threshold_matrix();
}
TEST_F(PreparedMaskTest, default_and_stripes) {
    default_and_stripes();
}
TEST_F(PreparedMaskTest, changing_frames) {
    changing_frames();
}
TEST_F(PreparedMaskTest, failures) {
    failures();
}
TEST_F(PreparedMaskTest, frame_guard) {
    frame_guard();
}
TEST_F(PreparedMaskTest, input_aliases) {
    input_aliases();
}
TEST_F(PreparedMaskTest, allocation_failure) {
    allocation_failure();
}
TEST_F(PreparedMaskTest, standalone_original) {
    standalone_original();
}
TEST_F(PreparedMaskTest, wrapper_move) {
    wrapper_move();
}
TEST_F(PreparedMaskTest, switching_routes_threads) {
    for (int threads : {1, 2, 4}) {
        cv::setNumThreads(threads);
        switching_routes();
    }
}
}  // namespace
