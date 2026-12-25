// SPDX-License-Identifier: Apache-2.0
#include "cpu_detector.hpp"
#include "cpu_dictionary_table.hpp"
#include "cpu_exposure_bracket_candidates.hpp"
#include "cpu_patch_threshold.hpp"
#include "cpu_region_proposals.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/core/utils/tls.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect/aruco_detector.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "coarse_mask.hpp"
#include "component_candidates.hpp"
#include "cpu_box_sample.hpp"
#include "cpu_candidates.hpp"
#include "cpu_coarse_component_search.hpp"
#include "cpu_component_candidates.hpp"
#include "cpu_contours.hpp"
#include "cpu_dictionary_buckets.hpp"
#include "cpu_edge_regions.hpp"
#include "cpu_gray8_input.hpp"
#include "cpu_grid_refine.hpp"
#include "cpu_grouping.hpp"
#include "cpu_local_component_mask.hpp"
#include "cpu_prepared_threshold.hpp"
#include "cpu_sparse_pyramid.hpp"
#include "cpu_threshold.hpp"
#include "quad_search.hpp"
#include "square_tag_contour.hpp"
#include "square_tag_decode.hpp"

namespace aruco3cuda::cpu {
namespace {
using Clock = std::chrono::steady_clock;
using hybrid::average_module_size;
using hybrid::CandidateNode;
using hybrid::filter_too_close_candidates;
using hybrid::find_quad_candidates;
using hybrid::MarkerCandidate;
using hybrid::reorder_corners;

void message(std::string* out, const std::string& value) {
    if (out != nullptr) {
        *out = value;
    }
}

// Return the rows that can affect a threshold contour, with its full local window.
cv::Range informative_rows(const cv::Mat& image, int halo) {
    const auto* first = image.ptr<unsigned char>(0);
    const auto* last = image.ptr<unsigned char>(image.rows - 1);
    const auto uniform = [&](const unsigned char* row) {
        return std::memcmp(row, row + 1, static_cast<std::size_t>(image.cols - 1)) == 0;
    };
    int start = 0, end = image.rows;
    if (uniform(first)) {
        while (start < end && std::memcmp(first, image.ptr<unsigned char>(start), image.cols) == 0)
            ++start;
        if (start == end)
            return {0, 0};
    }
    if (uniform(last)) {
        while (end > start && std::memcmp(last, image.ptr<unsigned char>(end - 1), image.cols) == 0)
            --end;
    }
    return {std::max(0, start - halo), std::min(image.rows, end + halo)};
}

// Only an edge with real contrast can enclose a tag and its outer quiet zone.
bool edge_has_contrast(const cv::Mat& image, bool horizontal, bool last) {
    const int count = horizontal ? image.cols : image.rows;
    const std::size_t step = horizontal ? 1 : image.step[0];
    const auto* first = image.ptr<unsigned char>(horizontal && last ? image.rows - 1 : 0) +
                        (!horizontal && last ? image.cols - 1 : 0);
    int lowest = 255, highest = 0;
    for (int i = 0; i < count; ++i) {
        const int value = first[static_cast<std::size_t>(i) * step];
        lowest = std::min(lowest, value);
        highest = std::max(highest, value);
        if (highest - lowest >= 8)
            return true;
    }
    return false;
}

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void finish_stage(double& time, bool profile, Clock::time_point begin,
                  Clock::time_point* next = nullptr) {
    if (!profile) {
        return;
    }
    time = elapsed_ms(begin);
    if (next != nullptr) {
        *next = Clock::now();
    }
}

cv::aruco::DetectorParameters to_detector_parameters(const DetectorConfig& config) {
    cv::aruco::DetectorParameters params;
    params.adaptiveThreshWinSizeMin = config.adaptive_thresh_win_size_min_px_;
    params.adaptiveThreshWinSizeMax = config.adaptive_thresh_win_size_max_px_;
    params.adaptiveThreshWinSizeStep = config.adaptive_thresh_win_size_step_px_;
    params.adaptiveThreshConstant = config.adaptive_thresh_constant_;
    params.minMarkerPerimeterRate = config.min_marker_perimeter_rate_;
    params.maxMarkerPerimeterRate = config.max_marker_perimeter_rate_;
    params.polygonalApproxAccuracyRate = config.polygonal_approx_accuracy_rate_;
    params.minCornerDistanceRate = config.min_corner_distance_rate_;
    params.minDistanceToBorder = config.min_distance_to_border_px_;
    params.markerBorderBits = config.marker_border_bits_;
    params.perspectiveRemovePixelPerCell = config.perspective_remove_pixel_per_cell_;
    params.perspectiveRemoveIgnoredMarginPerCell =
            config.perspective_remove_ignored_margin_per_cell_;
    params.maxErroneousBitsInBorderRate = config.max_erroneous_bits_in_border_rate_;
    params.minOtsuStdDev = config.min_otsu_std_dev_;
    params.errorCorrectionRate = config.error_correction_rate_;
    params.useAruco3Detection = config.use_aruco3_detection_;
    params.minSideLengthCanonicalImg = config.min_side_length_canonical_img_px_;
    params.minMarkerLengthRatioOriginalImg = config.min_marker_length_ratio_original_img_;
    params.minMarkerDistanceRate = config.min_marker_distance_rate_;
    params.minGroupDistance = static_cast<float>(config.min_group_distance_);
    params.cornerRefinementWinSize = config.corner_refinement_win_size_px_;
    params.relativeCornerRefinmentWinSize =
            static_cast<float>(config.relative_corner_refinement_win_size_);
    params.cornerRefinementMaxIterations = config.corner_refinement_max_iterations_;
    params.cornerRefinementMinAccuracy = config.corner_refinement_min_accuracy_px_;
    return params;
}

/// Computes the ratio of white pixels per cell. Same as OpenCV's
/// _extractCellPixelRatio.
cv::Mat extract_cell_pixel_ratio(const cv::Mat& image, const std::vector<cv::Point2f>& corners,
                                 int marker_size, int border_bits, int cell_size,
                                 double cell_margin_rate, double min_std_dev) {
    const int size_with_borders = marker_size + 2 * border_bits;
    const int cell_margin = static_cast<int>(cell_margin_rate * cell_size);
    const int result_size = size_with_borders * cell_size;

    std::vector<cv::Point2f> destination(4);
    destination[0] = cv::Point2f(0.0F, 0.0F);
    destination[1] = cv::Point2f(static_cast<float>(result_size) - 1.0F, 0.0F);
    destination[2] = cv::Point2f(static_cast<float>(result_size) - 1.0F,
                                 static_cast<float>(result_size) - 1.0F);
    destination[3] = cv::Point2f(0.0F, static_cast<float>(result_size) - 1.0F);

    const cv::Mat transformation = cv::getPerspectiveTransform(corners, destination);
    cv::Mat canonical;
    detail::warp_canonical(image, canonical, transformation, cv::Size(result_size, result_size));

    cv::Mat ratio(size_with_borders, size_with_borders, CV_32FC1, cv::Scalar::all(0));
    cv::Mat mean;
    cv::Mat stddev;
    const cv::Mat inner = canonical.colRange(cell_size / 2, canonical.cols - cell_size / 2)
                                  .rowRange(cell_size / 2, canonical.rows - cell_size / 2);
    cv::meanStdDev(inner, mean, stddev);
    if (stddev.ptr<double>(0)[0] < min_std_dev) {
        // A candidate with little variance is taken as all white or all black.
        // Otsu carries no meaning there.
        ratio.setTo(mean.ptr<double>(0)[0] > 127.0 ? 1.0 : 0.0);
        return ratio;
    }
    cv::threshold(canonical, canonical, 125, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    for (int y = 0; y < size_with_borders; ++y) {
        for (int x = 0; x < size_with_borders; ++x) {
            const cv::Rect cell(x * cell_size + cell_margin, y * cell_size + cell_margin,
                                cell_size - 2 * cell_margin, cell_size - 2 * cell_margin);
            const cv::Mat square = canonical(cell);
            ratio.at<float>(y, x) = static_cast<float>(cv::countNonZero(square)) /
                                    static_cast<float>(square.total());
        }
    }
    return ratio;
}

/// Counts the errors in the border cells. Same as OpenCV's _getBorderErrors.
int count_border_errors(const cv::Mat& ratio, int marker_size, int border_bits,
                        float valid_bit_threshold) {
    const int size_with_borders = marker_size + 2 * border_bits;
    int errors = 0;
    for (int y = 0; y < size_with_borders; ++y) {
        const auto* row = ratio.ptr<float>(y);
        for (int k = 0; k < border_bits; ++k) {
            if (row[k] > valid_bit_threshold) {
                ++errors;
            }
            if (row[size_with_borders - 1 - k] > valid_bit_threshold) {
                ++errors;
            }
        }
    }
    for (int x = border_bits; x < size_with_borders - border_bits; ++x) {
        for (int k = 0; k < border_bits; ++k) {
            if (ratio.ptr<float>(k)[x] > valid_bit_threshold) {
                ++errors;
            }
            if (ratio.ptr<float>(size_with_borders - 1 - k)[x] > valid_bit_threshold) {
                ++errors;
            }
        }
    }
    return errors;
}

/// Reject compact contours by their exact unit-chain length before expanding surviving ones.
/// CHAIN_APPROX_SIMPLE removes only collinear unit steps, so a segment contributes its
/// Chebyshev length. Expanding preserves findContours' starting vertex and traversal order.
void find_compact_quad_candidates(const cv::Mat& binary, const DetectorConfig& config,
                                  std::vector<std::vector<cv::Point2f>>& candidates,
                                  std::vector<std::vector<cv::Point>>& contours_out) {
    const int longest = std::max(binary.cols, binary.rows);
    const auto [min_perimeter, max_perimeter] =
            square_tag::marker_perimeter_limits(config, longest);
    std::vector<std::vector<cv::Point>> compact_contours;
    cv::findContours(binary, compact_contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
    std::vector<cv::Point> contour;
    std::vector<cv::Point> approximation;
    for (const std::vector<cv::Point>& compact : compact_contours) {
        std::size_t length = compact.size() == 1U ? 1U : 0U;
        for (std::size_t i = 0; i < compact.size(); ++i) {
            const cv::Point delta = compact[(i + 1U) % compact.size()] - compact[i];
            length += static_cast<std::size_t>(square_tag::run_steps(delta));
        }
        if (length < min_perimeter || length > max_perimeter) {
            continue;
        }
        square_tag::expand_contour_runs(compact, length, contour);
        if (!square_tag::fit_aruco_quad(contour, length, config, longest, false, approximation))
            continue;
        candidates.emplace_back(approximation.begin(), approximation.end());
        contours_out.push_back(contour);
    }
}

/// Immutable dictionary-only result for a fully definite exact codeword.
struct ExactDictionaryEntry {
    std::uint64_t code_ = 0U;
    int id_ = -1;
    int rotation_ = 0;
};

const ExactDictionaryEntry* find_exact_word(const std::vector<ExactDictionaryEntry>& entries,
                                            std::uint64_t code) {
    const auto entry =
            std::lower_bound(entries.begin(), entries.end(), code,
                             [](const ExactDictionaryEntry& candidate, std::uint64_t value) {
                                 return candidate.code_ < value;
                             });
    return entry != entries.end() && entry->code_ == code ? &*entry : nullptr;
}

void prepare_source_dictionary(const std::vector<std::array<std::uint64_t, 4>>& codes,
                               int total_bits, std::vector<ExactDictionaryEntry>& entries) {
    entries.reserve(codes.size() * 4);
    for (std::size_t id = 0; id < codes.size(); ++id)
        for (int rotation = 0; rotation < 4; ++rotation)
            entries.push_back({square_tag::convert_opencv_word(codes[id][rotation], total_bits),
                               static_cast<int>(id), rotation});
    // Keep the first ID and orientation for identical words, as in ordinary exact matching.
    std::stable_sort(entries.begin(), entries.end(),
                     [](const auto& left, const auto& right) { return left.code_ < right.code_; });
}

/// Each decode worker owns all mutable candidate sampling buffers.
struct DecodeWorkspace {
    std::vector<cv::Point2f> scaled_{4};
    cv::Mat canonical_;
    cv::Mat ratio_;
    detail::SparsePyramid sparse_;
    std::uint64_t sparse_epoch_ = 0U;
    std::vector<cv::Size> full_refinement_sizes_{1};
};

std::size_t select_decode_level(std::size_t contour_size, int canonical_perimeter,
                                const std::vector<float>& scales) {
    std::size_t level = 0;
    float best = std::numeric_limits<float>::max();
    for (std::size_t i = 0; i < scales.size(); ++i) {
        const float distance = static_cast<float>(contour_size) * scales[i] -
                               static_cast<float>(canonical_perimeter);
        if (distance > 0.0F && distance < best) {
            best = distance;
            level = i;
        }
    }
    return level;
}

struct CandidateImage {
    cv::Mat pixels_;
    cv::Size unpadded_size_;
    int box_step_ = 0;
    int trim_top_ = 0;
    int pad_top_ = 0;
    int pad_left_ = 0;
    int pyramid_levels_ = 0;
    int closest_level_ = 0;
    bool padded_ = false;
    bool bracket_ = false;
    bool use_local_components_ = false;
};

std::array<int, 4> candidate_edge_padding(const CandidateImage& frame, int neighborhood,
                                          unsigned edge_mask) {
    if (frame.trim_top_ != 0)
        edge_mask &= ~4U;
    if (frame.trim_top_ + frame.pixels_.rows != frame.unpadded_size_.height)
        edge_mask &= ~8U;
    const auto padding = [&](unsigned edge, bool horizontal, bool far) {
        return (edge_mask & edge) && edge_has_contrast(frame.pixels_, horizontal, far)
                       ? neighborhood
                       : 0;
    };
    return {padding(4U, true, false), padding(8U, true, true), padding(1U, false, false),
            padding(2U, false, true)};
}

void restore_candidate_rows(const CandidateImage& frame,
                            std::vector<std::vector<cv::Point2f>>& candidates,
                            std::vector<std::vector<cv::Point>>& contours) {
    if (!frame.padded_ && frame.trim_top_ != 0) {
        const cv::Point offset(0, frame.trim_top_);
        for (auto& quad : candidates)
            for (auto& corner : quad)
                corner += cv::Point2f(offset);
        for (auto& contour : contours)
            for (auto& point : contour)
                point += offset;
    }
}

bool needs_decoded_grid_fit(const std::vector<cv::Point2f>& corners, float rim_fit_side_px) {
    if (rim_fit_side_px == 0)
        return true;
    for (int i = 0; i < 4; ++i) {
        const auto edge = corners[i] - corners[(i + 1) % 4];
        if (edge.dot(edge) > rim_fit_side_px * rim_fit_side_px)
            return true;
    }
    return false;
}

void align_candidate_coordinates(const CandidateImage& frame, int image_width,
                                 std::vector<CandidateNode>& nodes) {
    if (frame.box_step_ != 0 || frame.padded_) {
        // Group in the segmentation grid, then map each sampling center to its
        // original pixel position. The existing decoder applies the width ratio.
        const float ratio = static_cast<float>(frame.unpadded_size_.width) / image_width;
        const float center = (frame.box_step_ - 2) / 2 + .5F;
        const auto align = [&](std::vector<cv::Point2f>& corners) {
            for (auto& point : corners) {
                if (frame.padded_)
                    point += cv::Point2f(-frame.pad_left_, frame.trim_top_ - frame.pad_top_);
                if (frame.box_step_ != 0)
                    point = ratio * (frame.box_step_ * point + cv::Point2f(center, center));
            }
        };
        for (auto& node : nodes) {
            align(node.corners_);
            for (auto& close : node.close_contours_)
                align(close.corners_);
        }
    }
}

struct FrameCandidateWorkspace {
    std::vector<int> ids_, rotations_;
    std::vector<std::uint8_t> valid_, visited_;
    std::vector<std::vector<std::size_t>> by_depth_;
    std::vector<std::size_t> pyramid_levels_, accepted_;
    std::vector<float> pyramid_scales_;
};

}  // namespace

class CpuDetector::Impl {
public:
    Status initialize(const std::string& dictionary_name, const DetectorConfig& config,
                      std::string* out_message, const CpuOptions& options);
    void invalidate_prepared_masks() noexcept { this->threshold_workspace_.invalidate(); }
    Status detect_guarded(const cv::Mat& image, CpuResult* out, std::string* out_message,
                          detail::DistantPrintRegions* native_regions,
                          detail::RepeatedPrintProposals* repeated,
                          detail::CpuRegionProposals* prior, float rim_fit_side_px);
    Status detect(const cv::Mat& image, CpuResult* out, std::string* out_message,
                  detail::DistantPrintRegions* native_regions,
                  detail::RepeatedPrintProposals* repeated, detail::CpuRegionProposals* prior,
                  float rim_fit_side_px);

private:
    Status detect_pass(const cv::Mat& image, CpuResult* out, std::string* out_message,
                       unsigned edge_mask, detail::DistantPrintRegions* native_regions = nullptr,
                       detail::RepeatedPrintProposals* repeated = nullptr,
                       detail::CpuRegionProposals* prior = nullptr, float rim_fit_side_px = 0);
    Status validate_pass(const cv::Mat& image, const CpuResult* out,
                         std::string* out_message) const;
    void begin_frame(const cv::Mat& image);
    std::vector<CandidateNode> group_candidate_nodes(
            const CandidateImage& frame, std::vector<std::vector<cv::Point2f>>& candidates,
            std::vector<std::vector<cv::Point>>& contours, CpuStageTimes& times,
            Clock::time_point trace_start);
    float candidate_image_scale(const cv::Mat& image, CandidateImage& frame) const;
    Status prepare_candidate_image(const cv::Mat& image, unsigned edge_mask, CandidateImage& frame,
                                   std::string* out_message);
    Status pad_candidate_image(CandidateImage& frame, int neighborhood, unsigned edge_mask,
                               std::string* out_message);
    void prepare_frame_pyramid(const cv::Mat& image, const CandidateImage& frame);
    bool prepare_candidate_masks(CandidateImage& frame, detail::CpuRegionProposals*& prior);
    void build_candidate_masks(const CandidateImage& frame);
    void trace_candidates(const cv::Mat& image, const CandidateImage& frame,
                          detail::CpuRegionProposals* prior, bool reuse,
                          detail::DistantPrintRegions* native_regions,
                          detail::RepeatedPrintProposals* repeated,
                          std::vector<std::vector<cv::Point2f>>& candidates,
                          std::vector<std::vector<cv::Point>>& contours);
    void append_window_contours(std::size_t window, const cv::Mat& mask,
                                std::vector<std::vector<cv::Point2f>>& quads,
                                std::vector<std::vector<cv::Point>>& paths);
    void trace_sampled_squares(const cv::Mat& image, const cv::Mat& mask,
                               std::vector<std::vector<cv::Point2f>>& candidates);
    void trace_threshold_windows(std::vector<std::vector<cv::Point2f>>& candidates,
                                 std::vector<std::vector<cv::Point>>& contours);
    void refine_full_level(const cv::Mat& level, cv::Size size, int window,
                           cv::InputOutputArray subpix_corners, std::vector<cv::Point2f>& corners,
                           DecodeWorkspace& workspace) const;
    void refine_pyramid_corners(const CandidateImage& frame, std::vector<cv::Point2f>& corners,
                                DecodeWorkspace& workspace) const;
    void refine_source_corners(const cv::Mat& image, std::vector<cv::Point2f>& corners,
                               DecodeWorkspace& workspace) const;
    void refine_decoded_grid(const cv::Mat& image, int id, float rim_fit_side_px,
                             std::vector<cv::Point2f>& corners, DecodeWorkspace& workspace);
    const std::vector<std::size_t>& accepted_candidates(std::size_t count);
    void refine_detections(const cv::Mat& image, const CandidateImage& frame,
                           const std::vector<CandidateNode>& nodes, float rim_fit_side_px,
                           CpuResult& result);
    void ensure_level(std::size_t level);
    void decode_candidates(std::vector<CandidateNode>& nodes, const cv::Mat& image,
                           int segmentation_width);
    void prepare_decode_batch(const std::vector<CandidateNode>& nodes,
                              const std::vector<std::size_t>& batch);
    bool decode_candidate(CandidateNode& node, std::size_t index, const cv::Mat& image,
                          float source_scale, DecodeWorkspace& workspace);
    bool parallel_candidates(std::size_t count) const;
    bool sparse_work_is_smaller(const std::vector<CandidateNode>& nodes, int closest) const;
    cv::Mat prefilter_components(const cv::Mat& binary);
    bool identify_one(const std::vector<cv::Point2f>& corners, const cv::Mat& image, float scale,
                      int* id, int* rotation, DecodeWorkspace& workspace, int pyramid_level);
    bool identify_square_payload(const cv::Mat& image, const std::vector<cv::Point2f>& corners,
                                 float source_scale, int* id, int* rotation) const;
    cv::Mat extract_ratios(const cv::Mat& image, DecodeWorkspace& workspace, int pyramid_level);
    bool identify_packed(const cv::Mat& ratio, int* id, int* rotation) const;
    bool match_word(std::uint64_t not_black, std::uint64_t selector, int max_errors, int* id,
                    int* rotation) const;

    bool initialized_ = false;
    apriltag_small_cpu::detail::CoarseMask sampled_mask_;
    apriltag_small_cpu::detail::QuadSearch sampled_quads_;
    bool sparse_active_ = false;
    int small_code_error_limit_ = -1;
    int small_border_error_limit_ = 0;
    std::uint64_t frame_epoch_ = 0U;
    DetectorConfig config_;
    CpuOptions options_;
    cv::aruco::DetectorParameters parameters_;
    cv::aruco::Dictionary dictionary_;
    std::vector<cv::Mat> decoded_grids_;
    std::vector<std::array<std::uint64_t, 4>> codes_;
    std::unique_ptr<detail::DictionaryByteIndex> dictionary_bytes_;
    std::vector<ExactDictionaryEntry> exact_dictionary_, source_dictionary_;
    std::uint64_t valid_code_bits_ = 0U;
    std::vector<cv::Mat> pyramid_;
    std::vector<cv::Size> pyramid_sizes_;
    std::size_t built_level_ = 0U;
    cv::Mat segmentation_;
    cv::Mat padded_segmentation_;
    std::vector<cv::Mat> binary_;
    detail::PreparedContourWorkspaces contour_workspaces_;
    std::vector<int> windows_;
    std::array<cv::Point2f, 4> destination_{};
    DecodeWorkspace serial_workspace_;
    FrameCandidateWorkspace frame_candidates_;
    cv::TLSData<DecodeWorkspace> parallel_workspaces_;
    cv::Mat component_labels_;
    cv::Mat component_statistics_;
    cv::Mat component_centroids_;
    cv::Mat filtered_binary_;
    std::vector<std::uint8_t> component_values_;
    detail::PreparedThresholdWorkspace threshold_workspace_{
            &this->contour_workspaces_, &this->options_, &this->config_, &this->binary_};
    detail::ComponentCandidates component_candidates_;
    apriltag_small_cpu::detail::ComponentCandidates local_components_;
    detail::CoarseComponentSearch coarse_components_;
    cv::Mat active_component_tiles_;
    std::vector<std::uint64_t> component_bits_;
    detail::ExposureBracketCandidates exposure_candidates_;
};

Status CpuDetector::Impl::initialize(const std::string& dictionary_name,
                                     const DetectorConfig& config, std::string* out_message,
                                     const CpuOptions& options) {
    this->initialized_ = false;
    const Status valid = config.validate(out_message);
    if (valid != Status::kOk) {
        return valid;
    }
    if (config.use_aruco3_detection_ && config.min_side_length_canonical_img_px_ <= 0) {
        message(out_message, "ArUco3 requires a positive canonical image side length");
        return Status::kInvalidConfig;
    }
    const int margin = static_cast<int>(config.perspective_remove_ignored_margin_per_cell_ *
                                        config.perspective_remove_pixel_per_cell_);
    if (config.perspective_remove_pixel_per_cell_ <= 2 * margin) {
        message(out_message, "cell margin leaves no sampled pixels");
        return Status::kInvalidConfig;
    }
    if (config.corner_refine_method_ != CornerRefineMethod::kNone &&
        config.corner_refine_method_ != CornerRefineMethod::kSubpix) {
        message(out_message, "unsupported corner refinement method");
        return Status::kInvalidConfig;
    }
    if (!std::isfinite(options.component_edge_band_px_) || options.component_edge_band_px_ < 0.0 ||
        options.component_edge_band_px_ > 64.0) {
        message(out_message, "component edge support band must be finite and within 0..64 pixels");
        return Status::kInvalidConfig;
    }
    if (!std::isfinite(options.packed_contour_transition_fraction_) ||
        options.packed_contour_transition_fraction_ < 0.0 ||
        options.packed_contour_transition_fraction_ > 1.0) {
        message(out_message, "packed contour transition fraction must be within [0,1]");
        return Status::kInvalidConfig;
    }
    if (options.threshold_parallel_min_pixels_ < 0) {
        message(out_message, "threshold_parallel_min_pixels must be nonnegative");
        return Status::kInvalidConfig;
    }
    if (options.min_parallel_candidates_ < 1) {
        message(out_message, "min_parallel_candidates must be positive");
        return Status::kInvalidConfig;
    }
    if (options.sparse_tile_side_px_ < 1 || options.sparse_tile_side_px_ > 65536) {
        message(out_message, "sparse_tile_side_px must be within 1..65536");
        return Status::kInvalidConfig;
    }
    if (!std::isfinite(options.sparse_full_level_ratio_) ||
        options.sparse_full_level_ratio_ <= 0.0 || options.sparse_full_level_ratio_ > 1.0) {
        message(out_message, "sparse_full_level_ratio must be finite and within (0,1]");
        return Status::kInvalidConfig;
    }
    if (!std::isfinite(options.sparse_max_work_ratio_) || options.sparse_max_work_ratio_ < 0.0) {
        message(out_message, "sparse_max_work_ratio must be finite and nonnegative");
        return Status::kInvalidConfig;
    }
    if (options.dense_decoded_grid_ && options.decoded_grid_radius_px_ == 0) {
        message(out_message, "dense decoded-grid fitting needs a nonzero grid radius");
        return Status::kInvalidConfig;
    }
    if (options.decoded_grid_radius_px_ != 0 &&
        (options.decoded_grid_radius_px_ < 2 || options.decoded_grid_radius_px_ > 32)) {
        message(out_message, "decoded grid refinement requires a radius of 2..32 pixels");
        return Status::kInvalidConfig;
    }
    if (options.sampled_square_stride_px_ != 0 &&
        (options.sampled_square_stride_px_ < 2 || options.sampled_square_stride_px_ > 4 ||
         options.local_component_min_side_ < 4 || options.local_component_min_side_ >= 32768 ||
         options.exposure_bracket_ || options.decode_at_source_resolution_ ||
         options.component_candidates_ || options.component_prefilter_)) {
        message(out_message,
                "sampled square search requires stride 2..4, minimum side 4..32767 and no "
                "competing candidate source");
        return Status::kInvalidConfig;
    }
    if (options.sampled_square_stride_px_ != 0 &&
        (options.sampled_square_minimum_ring_matches_ < 1 ||
         options.sampled_square_minimum_ring_matches_ > square_tag::kSourceRingSamples ||
         !(options.sampled_square_minimum_contrast_ > 0.F &&
           options.sampled_square_minimum_contrast_ <= 255.F))) {
        message(out_message,
                "sampled square search requires 1..32 border matches and contrast in (0, 255]");
        return Status::kInvalidConfig;
    }
    if (options.exposure_bracket_ &&
        (!detail::valid_exposure_bracket(*options.exposure_bracket_) ||
         !options.decode_at_source_resolution_ || options.candidate_box_stride_px_ != 0 ||
         options.local_component_min_transitions_ != 0 || options.search_frame_edges_)) {
        message(out_message,
                "invalid exposure masks, native tiles, border evidence or source-resolution "
                "options");
        return Status::kInvalidConfig;
    }
    if (options.decode_at_source_resolution_ &&
        (!config.use_aruco3_detection_ ||
         (!options.exposure_bracket_ && dictionary_name != "DICT_APRILTAG_36h11"))) {
        message(out_message,
                "source-resolution decoding requires ArUco3 with tag36h11 or exposure-bracket "
                "acquisition");
        return Status::kInvalidConfig;
    }
    if (options.candidate_box_stride_px_ != 0 &&
        (!options.decode_at_source_resolution_ || options.candidate_box_stride_px_ < 2 ||
         options.candidate_box_stride_px_ > 8)) {
        message(out_message,
                "candidate box stride must be zero, or 2..8 with source-resolution decoding");
        return Status::kInvalidConfig;
    }
    if (options.coarse_components_) {
        const auto& coarse = *options.coarse_components_;
        if (options.local_component_min_transitions_ == 0 || coarse.stride_ < 2 ||
            coarse.stride_ > 8 || coarse.threshold_ < 0 || coarse.threshold_ > 255 ||
            coarse.minimum_ring_matches_ < 1 || coarse.minimum_ring_matches_ > 32 ||
            !(coarse.minimum_ring_contrast_ > 0 && coarse.minimum_ring_contrast_ <= 255)) {
            message(out_message,
                    "coarse components require active local components and valid sampling bounds");
            return Status::kInvalidConfig;
        }
    }
    if (options.local_component_min_transitions_ < 0 ||
        options.local_component_min_transitions_ > 49 ||
        (options.local_component_min_transitions_ != 0 &&
         ((options.candidate_box_stride_px_ != 2 && options.candidate_box_stride_px_ != 3) ||
          options.local_component_contrast_ < 0 || options.local_component_contrast_ > 255 ||
          options.local_component_min_side_ < 4 ||
          options.local_component_max_side_ < options.local_component_min_side_ ||
          options.local_component_max_side_ >= 32768 || config.adaptive_thresh_constant_ < 1))) {
        message(out_message,
                "local components require stride 2 or 3, 1..49 transitions, a 0..255 contrast, a "
                "4..32767 side bound and a positive mean offset");
        return Status::kInvalidConfig;
    }
    if (options.search_frame_edges_ &&
        (!options.decode_at_source_resolution_ || config.min_distance_to_border_px_ != 0 ||
         options.decoded_grid_radius_px_ == 0)) {
        message(out_message,
                "frame-edge search requires source-resolution decoding, grid refinement and zero "
                "border distance");
        return Status::kInvalidConfig;
    }
    try {
        const auto dictionary = detail::resolve_dictionary(dictionary_name);
        if (!dictionary) {
            message(out_message, "unsupported dictionary: " + dictionary_name);
            return Status::kUnsupportedDictionary;
        }
        this->dictionary_ = *dictionary;
        this->small_code_error_limit_ = -1;
        if (dictionary_name == "DICT_APRILTAG_36h11" && config.marker_border_bits_ == 1 &&
            options.exposure_bracket_ && options.exposure_bracket_->native_tiles_) {
            const auto& tiles = *options.exposure_bracket_->native_tiles_;
            if (tiles.subpixel_max_diagonal_px_ > 0) {
                this->small_code_error_limit_ =
                        std::min(tiles.subpixel_max_code_errors_,
                                 static_cast<int>(this->dictionary_.maxCorrectionBits *
                                                  config.error_correction_rate_));
                this->small_border_error_limit_ =
                        std::min(tiles.subpixel_max_border_errors_,
                                 static_cast<int>(36 * config.max_erroneous_bits_in_border_rate_));
            }
        }
        if (this->dictionary_.markerSize > 7) {
            message(out_message, "packed dictionary supports marker sizes up to seven");
            return Status::kUnsupportedDictionary;
        }
        this->decoded_grids_.clear();
        if (options.decoded_grid_radius_px_ != 0) {
            this->decoded_grids_.resize(this->dictionary_.bytesList.rows);
            const int border = config.marker_border_bits_;
            const int grid_side = this->dictionary_.markerSize + 2 * border;
            for (int id = 0; id < this->dictionary_.bytesList.rows; ++id)
                this->dictionary_.generateImageMarker(id, grid_side, this->decoded_grids_[id],
                                                      border);
        }
        this->config_ = config;
        this->options_ = options;
        this->parameters_ = to_detector_parameters(config);
        this->parameters_.validBitIdThreshold = static_cast<float>(config.valid_bit_threshold_);
        this->windows_.clear();
        for (int window = config.adaptive_thresh_win_size_min_px_;
             window <= config.adaptive_thresh_win_size_max_px_;
             window += config.adaptive_thresh_win_size_step_px_) {
            this->windows_.push_back(window + ((window % 2 == 0) ? 1 : 0));
        }
        this->binary_.resize(this->windows_.size());
        this->contour_workspaces_.resize(this->windows_.size());
        const int bytes = (this->dictionary_.markerSize * this->dictionary_.markerSize + 7) / 8;
        this->codes_.resize(static_cast<std::size_t>(this->dictionary_.bytesList.rows));
        for (int id = 0; id < this->dictionary_.bytesList.rows; ++id) {
            const std::uint8_t* row = this->dictionary_.bytesList.ptr<std::uint8_t>(id);
            for (int rotation = 0; rotation < 4; ++rotation) {
                std::uint64_t code = 0U;
                for (int b = 0; b < bytes; ++b) {
                    code |= static_cast<std::uint64_t>(row[rotation * bytes + b]) << (8 * b);
                }
                this->codes_[static_cast<std::size_t>(id)][static_cast<std::size_t>(rotation)] =
                        code;
            }
        }
        this->dictionary_bytes_.reset();
        if (options.exact_dictionary_lookup_ && this->dictionary_.markerSize >= 6 &&
            static_cast<int>(this->dictionary_.maxCorrectionBits * config.error_correction_rate_) <=
                    3) {
            this->dictionary_bytes_ = std::make_unique<detail::DictionaryByteIndex>();
            this->dictionary_bytes_->initialize(this->codes_);
        }
        this->exact_dictionary_.clear();
        this->valid_code_bits_ = 0U;
        const int total_bits = this->dictionary_.markerSize * this->dictionary_.markerSize;
        for (int index = 0; index < total_bits; ++index) {
            this->valid_code_bits_ |= std::uint64_t{1}
                                      << square_tag::opencv_dictionary_bit(index, total_bits);
        }
        if (options.exact_dictionary_lookup_) {
            this->exact_dictionary_.reserve(this->codes_.size() * 4U);
            for (const auto& rotations : this->codes_) {
                for (const std::uint64_t code : rotations) {
                    this->exact_dictionary_.push_back({code & this->valid_code_bits_, -1, 0});
                }
            }
            std::sort(this->exact_dictionary_.begin(), this->exact_dictionary_.end(),
                      [](const ExactDictionaryEntry& first, const ExactDictionaryEntry& second) {
                          return first.code_ < second.code_;
                      });
            this->exact_dictionary_.erase(
                    std::unique(this->exact_dictionary_.begin(), this->exact_dictionary_.end(),
                                [](const ExactDictionaryEntry& first,
                                   const ExactDictionaryEntry& second) {
                                    return first.code_ == second.code_;
                                }),
                    this->exact_dictionary_.end());
            const int max_errors = static_cast<int>(this->dictionary_.maxCorrectionBits *
                                                    config.error_correction_rate_);
            // Precompute the complete ordinary scan, including an earlier non-perfect ID
            // if it satisfies the configured correction limit. No dictionary distance
            // invariant is assumed, and initialization work never depends on a frame.
            for (ExactDictionaryEntry& entry : this->exact_dictionary_) {
                this->match_word(entry.code_, this->valid_code_bits_, max_errors, &entry.id_,
                                 &entry.rotation_);
            }
        }
        this->source_dictionary_.clear();
        // Arc rounds cell corners but preserves the center of every cell.
        if (options.shared_square_payload_ || (options.sampled_square_stride_px_ != 0 &&
                                               triorb::find_family(dictionary_name) != nullptr))
            prepare_source_dictionary(this->codes_, total_bits, this->source_dictionary_);
        const int side = (this->dictionary_.markerSize + 2 * config.marker_border_bits_) *
                         config.perspective_remove_pixel_per_cell_;
        const float end = static_cast<float>(side - 1);
        this->destination_ = {cv::Point2f(0.0F, 0.0F), cv::Point2f(end, 0.0F),
                              cv::Point2f(end, end), cv::Point2f(0.0F, end)};
        this->pyramid_.clear();
        this->pyramid_sizes_.clear();
        this->initialized_ = true;
        return Status::kOk;
    } catch (const std::exception& error) {
        message(out_message, std::string("CPU detector initialization: ") + error.what());
        return Status::kInvalidConfig;
    }
}

bool CpuDetector::Impl::sparse_work_is_smaller(const std::vector<CandidateNode>& nodes,
                                               int closest) const {
    if (this->options_.sparse_max_work_ratio_ == 0.0 || nodes.empty()) {
        return true;
    }
    const int tile = this->options_.sparse_tile_side_px_;
    const int minimum_perimeter = 4 * this->config_.min_side_length_canonical_img_px_;
    int maximum_level = closest;
    double regional_work = 0.0;
    const auto& scales = this->frame_candidates_.pyramid_scales_;
    for (const CandidateNode& node : nodes) {
        const int decode_level = static_cast<int>(
                select_decode_level(node.contour_.size(), minimum_perimeter, scales));
        const int target_level = std::max(decode_level, std::max(0, closest - 1));
        maximum_level = std::max(maximum_level, target_level);
        const cv::Size size = this->pyramid_sizes_[static_cast<std::size_t>(target_level)];
        const float scale = scales[static_cast<std::size_t>(target_level)];
        float minimum_x = std::numeric_limits<float>::max();
        float minimum_y = minimum_x;
        float maximum_x = -minimum_x;
        float maximum_y = -minimum_y;
        for (const cv::Point2f& corner : node.corners_) {
            minimum_x = std::min(minimum_x, corner.x * scale);
            minimum_y = std::min(minimum_y, corner.y * scale);
            maximum_x = std::max(maximum_x, corner.x * scale);
            maximum_y = std::max(maximum_y, corner.y * scale);
        }
        // Include a typical refinement patch in the work estimate. This is a cost
        // decision only: actual sampling still validates every iteration footprint.
        const int refinement_level = std::max(0, closest - 1);
        const cv::Size refinement_size =
                this->pyramid_sizes_[static_cast<std::size_t>(refinement_level)];
        const int radius = std::max(refinement_size.width, refinement_size.height) > 1080 ? 5 : 3;
        const double margin =
                std::ldexp(static_cast<double>(radius + 3), refinement_level - target_level);
        const int left = std::max(0, cvFloor(static_cast<double>(minimum_x) - margin));
        const int top = std::max(0, cvFloor(static_cast<double>(minimum_y) - margin));
        const int right =
                std::min(size.width, cvCeil(static_cast<double>(maximum_x) + margin + 1.0));
        const int bottom =
                std::min(size.height, cvCeil(static_cast<double>(maximum_y) + margin + 1.0));
        cv::Rect request(left, top, std::max(0, right - left), std::max(0, bottom - top));
        for (int level = target_level; level > 0 && !request.empty(); --level) {
            const cv::Size current = this->pyramid_sizes_[static_cast<std::size_t>(level)];
            const int x = request.x / tile * tile;
            const int y = request.y / tile * tile;
            const int end_x = std::min(current.width, (request.br().x + tile - 1) / tile * tile);
            const int end_y = std::min(current.height, (request.br().y + tile - 1) / tile * tile);
            regional_work += static_cast<double>(end_x - x) * (end_y - y);
            const cv::Size parent = this->pyramid_sizes_[static_cast<std::size_t>(level - 1)];
            const int source_x = std::max(0, 2 * x - 2);
            const int source_y = std::max(0, 2 * y - 2);
            const int source_end_x = std::min(parent.width, 2 * (end_x - 1) + 3);
            const int source_end_y = std::min(parent.height, 2 * (end_y - 1) + 3);
            request =
                    cv::Rect(source_x, source_y, source_end_x - source_x, source_end_y - source_y);
        }
    }
    double full_work = 0.0;
    for (int level = 1; level <= maximum_level; ++level) {
        const cv::Size size = this->pyramid_sizes_[static_cast<std::size_t>(level)];
        full_work += static_cast<double>(size.width) * size.height;
    }
    return regional_work < full_work * this->options_.sparse_max_work_ratio_;
}

void CpuDetector::Impl::ensure_level(std::size_t level) {
    while (this->built_level_ < level) {
        const std::size_t next = this->built_level_ + 1U;
        cv::pyrDown(this->pyramid_[this->built_level_], this->pyramid_[next],
                    this->pyramid_sizes_[next]);
        this->built_level_ = next;
    }
}

cv::Mat CpuDetector::Impl::prefilter_components(const cv::Mat& binary) {
    const int longest = std::max(binary.cols, binary.rows);
    std::size_t minimum =
            static_cast<std::size_t>(this->config_.min_marker_perimeter_rate_ * longest);
    if (this->config_.use_aruco3_detection_ &&
        this->config_.min_side_length_canonical_img_px_ != 0) {
        minimum = static_cast<std::size_t>(4 * this->config_.min_side_length_canonical_img_px_);
    }
    // A boundary visit has one directed neighbor state; there are at most eight per
    // foreground pixel. An eight-connected component below this conservative bound
    // cannot contain a contour surviving the perimeter filter. Removing it cannot
    // change the boundaries of another eight-disconnected foreground component.
    if (minimum <= 8U) {
        return binary;
    }
    const int count = cv::connectedComponentsWithStats(
            binary, this->component_labels_, this->component_statistics_,
            this->component_centroids_, 8, CV_32S, cv::CCL_GRANA);
    this->component_values_.assign(static_cast<std::size_t>(count), 255U);
    this->component_values_[0] = 0U;
    bool changed = false;
    for (int label = 1; label < count; ++label) {
        const int area = this->component_statistics_.at<int>(label, cv::CC_STAT_AREA);
        if (static_cast<std::size_t>(area) * 8U < minimum) {
            this->component_values_[static_cast<std::size_t>(label)] = 0U;
            changed = true;
        }
    }
    if (!changed) {
        return binary;
    }
    this->filtered_binary_.create(binary.size(), CV_8UC1);
    for (int y = 0; y < binary.rows; ++y) {
        const int* labels = this->component_labels_.ptr<int>(y);
        std::uint8_t* destination = this->filtered_binary_.ptr<std::uint8_t>(y);
        for (int x = 0; x < binary.cols; ++x) {
            destination[x] = this->component_values_[static_cast<std::size_t>(labels[x])];
        }
    }
    return this->filtered_binary_;
}

cv::Mat CpuDetector::Impl::extract_ratios(const cv::Mat& image, DecodeWorkspace& workspace,
                                          int pyramid_level) {
    const int marker_size = this->dictionary_.markerSize;
    const int border = this->config_.marker_border_bits_;
    const int cell_size = this->config_.perspective_remove_pixel_per_cell_;
    if (!this->options_.fused_cells_ && !this->sparse_active_) {
        return extract_cell_pixel_ratio(image, workspace.scaled_, marker_size, border, cell_size,
                                        this->config_.perspective_remove_ignored_margin_per_cell_,
                                        this->config_.min_otsu_std_dev_);
    }
    const int cells = marker_size + 2 * border;
    const int side = cells * cell_size;
    const int margin =
            static_cast<int>(this->config_.perspective_remove_ignored_margin_per_cell_ * cell_size);
    if (this->sparse_active_) {
        if (workspace.sparse_epoch_ != this->frame_epoch_) {
            workspace.sparse_.reset(this->options_.sparse_tile_side_px_,
                                    this->options_.sparse_full_level_ratio_);
            workspace.sparse_epoch_ = this->frame_epoch_;
        }
        workspace.sparse_.warp(this->pyramid_[0], this->pyramid_sizes_, pyramid_level,
                               workspace.scaled_, cv::Size(side, side), &workspace.canonical_);
    } else {
        const cv::Mat transform =
                cv::getPerspectiveTransform(workspace.scaled_.data(), this->destination_.data());
        detail::warp_canonical(image, workspace.canonical_, transform, cv::Size(side, side));
    }
    workspace.ratio_.create(cells, cells, CV_32FC1);
    const int inset = cell_size / 2;
    if (!detail::sampled_patch_has_contrast(workspace.canonical_, inset,
                                            this->config_.min_otsu_std_dev_)) {
        cv::Scalar mean, stddev;
        const cv::Rect inner(inset, inset, side - 2 * inset, side - 2 * inset);
        cv::meanStdDev(workspace.canonical_(inner), mean, stddev);
        if (stddev[0] < this->config_.min_otsu_std_dev_) {
            workspace.ratio_.setTo(mean[0] > 127.0 ? 1.0 : 0.0);
            return workspace.ratio_;
        }
    }
    const auto cutoff = detail::small_patch_otsu(workspace.canonical_);
    const bool compare_intensities = cutoff.has_value() || this->options_.dryrun_otsu_;
    int otsu;
    if (cutoff) {
        otsu = *cutoff;
    } else {
        const int mode =
                cv::THRESH_BINARY | cv::THRESH_OTSU | (compare_intensities ? cv::THRESH_DRYRUN : 0);
        otsu = static_cast<int>(
                cv::threshold(workspace.canonical_, workspace.canonical_, 125., 255., mode));
    }
    const int samples = cell_size - 2 * margin;
    const float area = static_cast<float>(samples * samples);
    for (int y = 0; y < cells; ++y) {
        float* ratios = workspace.ratio_.ptr<float>(y);
        for (int x = 0; x < cells; ++x) {
            int count = 0;
            for (int sy = 0; sy < samples; ++sy) {
                const std::uint8_t* source =
                        workspace.canonical_.ptr<std::uint8_t>(y * cell_size + margin + sy) +
                        x * cell_size + margin;
                for (int sx = 0; sx < samples; ++sx) {
                    count += (compare_intensities ? source[sx] > otsu : source[sx] != 0U) ? 1 : 0;
                }
            }
            ratios[x] = static_cast<float>(count) / area;
        }
    }
    return workspace.ratio_;
}

bool CpuDetector::Impl::identify_packed(const cv::Mat& ratio, int* id, int* rotation) const {
    const int size = this->dictionary_.markerSize;
    const int total = size * size;
    const int border = this->config_.marker_border_bits_;
    const float lower = this->parameters_.validBitIdThreshold;
    const float upper = 1.0F - lower;
    std::uint64_t not_black = 0U;
    std::uint64_t not_white = 0U;
    for (int y = 0; y < size; ++y) {
        const float* row = ratio.ptr<float>(y + border) + border;
        for (int x = 0; x < size; ++x) {
            const int index = y * size + x;
            const std::uint64_t mask = std::uint64_t{1}
                                       << square_tag::opencv_dictionary_bit(index, total);
            if (row[x] > lower) {
                not_black |= mask;
            }
            if (row[x] < upper) {
                not_white |= mask;
            }
        }
    }
    const int max_errors = static_cast<int>(this->dictionary_.maxCorrectionBits *
                                            this->config_.error_correction_rate_);
    const std::uint64_t selector = not_black ^ not_white;
    // A cell set in both masks contributes one error for every possible codeword.
    const auto unavoidable = not_black & not_white;
    if (unavoidable != 0 && square_tag::bit_count(unavoidable) > max_errors)
        return false;
    if (this->options_.exact_dictionary_lookup_ && selector == this->valid_code_bits_) {
        const auto* found = find_exact_word(this->exact_dictionary_, not_black);
        if (found && found->id_ >= 0) {
            *id = found->id_;
            *rotation = found->rotation_;
            return true;
        }
        if (max_errors == 0)
            return false;
    }
    return this->match_word(not_black, selector, max_errors, id, rotation);
}

bool CpuDetector::Impl::match_word(std::uint64_t not_black, std::uint64_t selector, int max_errors,
                                   int* id, int* rotation) const {
    const auto distance = [&](std::size_t candidate, int angle) {
        return square_tag::bit_count(not_black ^ (selector & this->codes_[candidate][angle]));
    };
    // A cell that sets neither mask is a wildcard. An indexed byte containing one
    // can agree without an exact code match, so preserve the ordinary scan in that case.
    if (this->dictionary_bytes_ && ((not_black | selector) & UINT32_MAX) == UINT32_MAX)
        return this->dictionary_bytes_->lookup(not_black, max_errors, distance, id, rotation);
    for (std::size_t index = 0; index < this->codes_.size(); ++index) {
        int best = 65;
        int best_rotation = 0;
        for (int r = 0; r < 4; ++r) {
            const int errors = distance(index, r);
            if (errors < best) {
                best = errors;
                best_rotation = r;
                if (best == 0) {
                    break;
                }
            }
        }
        if (best <= max_errors) {
            *id = static_cast<int>(index);
            *rotation = best_rotation;
            return true;
        }
    }
    return false;
}

bool CpuDetector::Impl::identify_square_payload(const cv::Mat& image,
                                                const std::vector<cv::Point2f>& corners,
                                                float source_scale, int* id, int* rotation) const {
    namespace tag = square_tag;
    const tag::Quad quad{corners[0] * source_scale, corners[1] * source_scale,
                         corners[2] * source_scale, corners[3] * source_scale};
    const float contrast = std::max(1.0F, static_cast<float>(this->config_.min_otsu_std_dev_));
    const auto match = tag::decode_square_candidate<false, true>(
            image, quad,
            {this->dictionary_.markerSize, this->config_.marker_border_bits_,
             tag::kSourceRingSamples, contrast, 0},
            [&](MarkerCode bits) -> tag::SquareCandidateDecode<> {
                if (const auto* found = find_exact_word(this->source_dictionary_, bits))
                    return {found->id_, found->rotation_, 0};
                return {};
            });
    if (match.id < 0)
        return false;
    *id = match.id;
    *rotation = match.rotation;
    return true;
}

bool CpuDetector::Impl::identify_one(const std::vector<cv::Point2f>& corners, const cv::Mat& image,
                                     float scale, int* id, int* rotation,
                                     DecodeWorkspace& workspace, int pyramid_level) {
    for (std::size_t c = 0; c < 4U; ++c) {
        workspace.scaled_[c] = corners[c] * scale;
    }
    const cv::Mat ratio = this->extract_ratios(image, workspace, pyramid_level);
    const int size = this->dictionary_.markerSize;
    const int border = this->config_.marker_border_bits_;
    const int max_errors =
            static_cast<int>(size * size * this->config_.max_erroneous_bits_in_border_rate_);
    if (count_border_errors(ratio, size, border, this->parameters_.validBitIdThreshold) >
        max_errors) {
        return false;
    }
    if (this->options_.packed_dictionary_ || this->options_.exact_dictionary_lookup_) {
        return this->identify_packed(ratio, id, rotation);
    }
    return this->dictionary_.identify(ratio(cv::Rect(border, border, size, size)), *id, *rotation,
                                      this->config_.error_correction_rate_,
                                      this->parameters_.validBitIdThreshold);
}

Status CpuDetector::Impl::detect_guarded(const cv::Mat& image, CpuResult* out,
                                         std::string* out_message,
                                         detail::DistantPrintRegions* native_regions,
                                         detail::RepeatedPrintProposals* repeated,
                                         detail::CpuRegionProposals* prior, float rim_fit_side_px) {
    detail::PreparedMaskFrameGuard frame(this->threshold_workspace_);
    return this->detect(image, out, out_message, native_regions, repeated, prior, rim_fit_side_px);
}

Status CpuDetector::Impl::detect(const cv::Mat& image, CpuResult* out, std::string* out_message,
                                 detail::DistantPrintRegions* native_regions,
                                 detail::RepeatedPrintProposals* repeated,
                                 detail::CpuRegionProposals* prior, float rim_fit_side_px) {
    if (!this->options_.search_frame_edges_ || out == nullptr || !this->initialized_) {
        return this->detect_pass(image, out, out_message, 0U, native_regions, repeated, prior,
                                 rim_fit_side_px);
    }
    CpuResult frame;
    const Status status =
            this->detect_pass(image, &frame, out_message, 0U, native_regions, repeated);
    if (status != Status::kOk)
        return status;
    try {
        const bool profile = this->options_.profile_stages_;
        auto start = profile ? Clock::now() : Clock::time_point{};
        const auto regions = detail::edge_regions(image, this->options_.frame_edge_max_pixels_);
        if (profile)
            frame.stage_times_.preprocess_ms_ += elapsed_ms(start);
        for (const auto& region : regions) {
            // Only the original field of view can be extended. The other ROI sides
            // are ordinary cuts through real image pixels.
            const unsigned mask =
                    (region.x == 0 ? 1U : 0U) | (region.br().x == image.cols ? 2U : 0U) |
                    (region.y == 0 ? 4U : 0U) | (region.br().y == image.rows ? 8U : 0U);
            CpuResult local;
            const auto retry_status = this->detect_pass(image(region), &local, out_message, mask);
            if (retry_status != Status::kOk)
                return retry_status;
            const std::size_t original_count = frame.ids_.size();
            if (profile)
                start = Clock::now();
            for (std::size_t i = 0; i < local.ids_.size(); ++i) {
                auto& corners = local.corners_[i];
                for (auto& point : corners)
                    point += cv::Point2f(region.tl());
                const auto touches = [&](cv::Point2f p) {
                    return p.x <= 3 || p.y <= 3 || p.x >= image.cols - 4 || p.y >= image.rows - 4;
                };
                if (!std::any_of(corners.begin(), corners.end(), touches))
                    continue;
                const auto duplicate = [&](const auto& previous) {
                    const double radius = .2 * std::min(cv::norm(corners[0] - corners[2]),
                                                        cv::norm(previous[0] - previous[2]));
                    for (int offset = 0; offset < 4; ++offset) {
                        bool same = true;
                        for (int c = 0; c < 4; ++c)
                            same &= cv::norm(previous[(c + offset) % 4] - corners[c]) <= radius;
                        if (same)
                            return true;
                    }
                    return false;
                };
                if (std::any_of(frame.corners_.begin(), frame.corners_.end(), duplicate))
                    continue;
                const int id = local.ids_[i];
                const int budget = static_cast<int>(this->dictionary_.maxCorrectionBits *
                                                    this->config_.error_correction_rate_);
                const int ring_budget = static_cast<int>(
                        this->dictionary_.markerSize * this->dictionary_.markerSize *
                        this->config_.max_erroneous_bits_in_border_rate_);
                if (!detail::visible_grid_matches(image, this->decoded_grids_[id], corners, budget,
                                                  ring_budget, this->config_.marker_border_bits_))
                    continue;
                frame.ids_.push_back(id);
                frame.corners_.push_back(std::move(corners));
            }
            frame.candidate_count_ += local.candidate_count_;
            frame.rejected_count_ += local.rejected_count_ + local.ids_.size() -
                                     (frame.ids_.size() - original_count);
            if (profile) {
                auto& times = frame.stage_times_;
                times.preprocess_ms_ += local.stage_times_.preprocess_ms_;
                times.threshold_ms_ += local.stage_times_.threshold_ms_;
                times.candidates_ms_ += local.stage_times_.candidates_ms_;
                times.trace_ms_ += local.stage_times_.trace_ms_;
                times.group_ms_ += local.stage_times_.group_ms_;
                times.decode_ms_ += local.stage_times_.decode_ms_;
                times.refine_ms_ += local.stage_times_.refine_ms_ + elapsed_ms(start);
            }
        }
        *out = std::move(frame);
        return Status::kOk;
    } catch (const std::exception& error) {
        message(out_message, std::string("frame-edge search: ") + error.what());
        return Status::kInvalidImage;
    }
}
namespace {

std::size_t bucket_by_depth(const std::vector<CandidateNode>& nodes,
                            std::vector<std::vector<std::size_t>>& buckets) {
    int maximum = 0;
    for (const auto& node : nodes)
        maximum = std::max(maximum, node.depth_);
    const auto count = static_cast<std::size_t>(maximum) + 1;
    if (buckets.size() < count)
        buckets.resize(count);
    for (std::size_t depth = 0; depth < count; ++depth)
        buckets[depth].clear();
    for (std::size_t i = 0; i < nodes.size(); ++i)
        buckets[static_cast<std::size_t>(nodes[i].depth_)].push_back(i);
    return count;
}

std::size_t suppress_ancestors(const std::vector<CandidateNode>& nodes, int parent,
                               std::vector<std::uint8_t>& visited) {
    std::size_t newly_visited = 0;
    while (parent != -1) {
        const auto index = static_cast<std::size_t>(parent);
        newly_visited += visited[index] == 0U;
        visited[index] = 1U;
        parent = nodes[index].parent_;
    }
    return newly_visited;
}

}  // namespace

bool CpuDetector::Impl::parallel_candidates(std::size_t count) const {
    return this->options_.parallel_decode_ && cv::getNumThreads() > 1 && count > 1U &&
           count >= static_cast<std::size_t>(this->options_.min_parallel_candidates_);
}

void CpuDetector::Impl::prepare_decode_batch(const std::vector<CandidateNode>& nodes,
                                             const std::vector<std::size_t>& batch) {
    auto& scratch = this->frame_candidates_;
    std::size_t maximum_level = 0;
    const int perimeter = this->config_.min_side_length_canonical_img_px_ * 4;
    for (const auto index : batch) {
        scratch.visited_[index] = 1U;
        if (!this->config_.use_aruco3_detection_)
            continue;
        const auto level = select_decode_level(nodes[index].contour_.size(), perimeter,
                                               scratch.pyramid_scales_);
        scratch.pyramid_levels_[index] = level;
        maximum_level = std::max(maximum_level, level);
    }
    // No worker may mutate the shared pyramid after this point.
    if (!this->sparse_active_)
        this->ensure_level(maximum_level);
}

bool CpuDetector::Impl::decode_candidate(CandidateNode& node, std::size_t index,
                                         const cv::Mat& image, float source_scale,
                                         DecodeWorkspace& workspace) {
    auto& scratch = this->frame_candidates_;
    int* id = &scratch.ids_[index];
    int* rotation = &scratch.rotations_[index];
    const auto level = scratch.pyramid_levels_[index];
    const auto try_contours = [&](const auto& identify) {
        if (identify(node.corners_))
            return true;
        for (const auto& close : node.close_contours_) {
            if (identify(close.corners_)) {
                node.corners_ = close.corners_;
                node.contour_ = close.contour_;
                return true;
            }
        }
        return false;
    };
    const auto canonical = [&](const std::vector<cv::Point2f>& corners) {
        return this->identify_one(corners, this->pyramid_[level], scratch.pyramid_scales_[level],
                                  id, rotation, workspace, static_cast<int>(level));
    };
    if (try_contours(canonical))
        return true;

    // Sparse cell centers may read another rotation of the same word. Only
    // use that signal once canonical cell-area votes have rejected the group.
    const auto native = [&](const std::vector<cv::Point2f>& corners) {
        return this->identify_square_payload(image, corners, source_scale, id, rotation);
    };
    if (!this->source_dictionary_.empty() && try_contours(native))
        return true;

    if (this->small_code_error_limit_ < 0)
        return false;
    const auto word = detail::read_tile_payload36(image, node.corners_,
                                                  *this->options_.exposure_bracket_->native_tiles_,
                                                  this->small_border_error_limit_);
    return word &&
           this->match_word(square_tag::convert_opencv_word(*word, 36), this->valid_code_bits_,
                            this->small_code_error_limit_, id, rotation);
}

void CpuDetector::Impl::decode_candidates(std::vector<CandidateNode>& nodes, const cv::Mat& image,
                                          int segmentation_width) {
    auto& scratch = this->frame_candidates_;
    const auto count = nodes.size();
    scratch.ids_.assign(count, -1);
    scratch.rotations_.assign(count, 0);
    scratch.valid_.assign(count, 0U);
    scratch.visited_.assign(count, 0U);
    scratch.pyramid_levels_.assign(count, 0U);
    const auto depth_count = bucket_by_depth(nodes, scratch.by_depth_);
    const float source_scale = static_cast<float>(image.cols) / segmentation_width;
    std::size_t counter = 0;
    for (std::size_t depth = 0; depth < depth_count && counter < count; ++depth) {
        const auto& batch = scratch.by_depth_[depth];
        this->prepare_decode_batch(nodes, batch);
        const bool parallel = this->parallel_candidates(batch.size());
        const auto decode_batch = [&](const cv::Range& range) {
            DecodeWorkspace& workspace =
                    parallel ? this->parallel_workspaces_.getRef() : this->serial_workspace_;
            for (int position = range.start; position < range.end; ++position) {
                const auto index = batch[static_cast<std::size_t>(position)];
                scratch.valid_[index] =
                        this->decode_candidate(nodes[index], index, image, source_scale, workspace);
            }
        };
        const cv::Range range(0, static_cast<int>(batch.size()));
        if (parallel)
            cv::parallel_for_(range, decode_batch, cv::getNumThreads());
        else
            decode_batch(range);

        for (const auto index : batch)
            if (scratch.valid_[index])
                counter += suppress_ancestors(nodes, nodes[index].parent_, scratch.visited_);
        counter += batch.size();
    }
}

float CpuDetector::Impl::candidate_image_scale(const cv::Mat& image, CandidateImage& frame) const {
    float scale = 1.0F;
    frame.bracket_ = this->options_.exposure_bracket_.has_value();
    if (!frame.bracket_ && this->config_.use_aruco3_detection_) {
        const float canonical = static_cast<float>(this->config_.min_side_length_canonical_img_px_);
        scale = canonical /
                (canonical + static_cast<float>(std::max(image.cols, image.rows)) *
                                     this->config_.min_marker_length_ratio_original_img_);
        if (frame.box_step_ > 0)
            scale = 1.0F / frame.box_step_;
        const float image_area = static_cast<float>(static_cast<double>(image.cols) * image.rows);
        const float marker_area = canonical * canonical;
        frame.pyramid_levels_ =
                std::max(0, static_cast<int>(std::log2(image_area / marker_area) / 2.0F));
        const float scaled_area = image_area * scale * scale;
        frame.closest_level_ = std::max(0, cvRound(std::log2(image_area / scaled_area) / 2.0F));
        frame.pyramid_levels_ = std::max(frame.pyramid_levels_, frame.closest_level_);
        if (this->options_.decode_at_source_resolution_) {
            frame.pyramid_levels_ = 0;
            frame.closest_level_ = 0;
        }
    }
    return scale;
}

Status CpuDetector::Impl::prepare_candidate_image(const cv::Mat& image, unsigned edge_mask,
                                                  CandidateImage& frame, std::string* out_message) {
    if (this->options_.sampled_square_stride_px_ != 0) {
        frame.pixels_ = image;
        // Quads are mapped to the input before grouping and decoding.
        frame.unpadded_size_ = image.size();
        this->sparse_active_ = false;
        return Status::kOk;
    }
    frame.box_step_ = this->options_.candidate_box_stride_px_;
    const int box_step = frame.box_step_;
    const float scale = this->candidate_image_scale(image, frame);
    const int minimum_extent = box_step > 0 ? 1 : 0;
    const cv::Size segmentation_size(std::max(minimum_extent, cvRound(scale * image.cols)),
                                     std::max(minimum_extent, cvRound(scale * image.rows)));
    if (segmentation_size.empty()) {
        message(out_message, "downscaling produces an empty segmentation image");
        return Status::kInvalidImage;
    }
    cv::Mat& segmentation = frame.pixels_;
    segmentation = image;
    if (scale != 1.0F) {
        if (box_step != 0) {
            detail::sample_box_grid(image, this->segmentation_, segmentation_size, box_step);
        } else {
            cv::resize(image, this->segmentation_, segmentation_size);
        }
        segmentation = this->segmentation_;
    }
    const int neighborhood = this->windows_.back() / 2 + 2;
    int trim_top = 0;
    if (!frame.bracket_ && this->options_.decode_at_source_resolution_ &&
        segmentation.cols >= segmentation.rows && this->config_.adaptive_thresh_constant_ >= 1.0) {
        const cv::Range rows = informative_rows(segmentation, neighborhood);
        if (rows.empty()) {
            segmentation.release();
            return Status::kOk;
        }
        trim_top = rows.start;
        segmentation = segmentation.rowRange(rows);
    }
    frame.unpadded_size_ = segmentation_size;
    frame.trim_top_ = trim_top;
    return this->pad_candidate_image(frame, neighborhood, edge_mask, out_message);
}

Status CpuDetector::Impl::pad_candidate_image(CandidateImage& frame, int neighborhood,
                                              unsigned edge_mask, std::string* out_message) {
    cv::Mat& segmentation = frame.pixels_;
    const auto [pad_top, pad_bottom, pad_left, pad_right] =
            candidate_edge_padding(frame, neighborhood, edge_mask);
    const bool padded = pad_top + pad_bottom + pad_left + pad_right != 0;
    if (padded) {
        if (static_cast<std::int64_t>(segmentation.cols + pad_left + pad_right) *
                    (segmentation.rows + pad_top + pad_bottom) >
            std::numeric_limits<int>::max()) {
            message(out_message, "padded candidate image exceeds INT_MAX pixels");
            return Status::kInvalidImage;
        }
        cv::copyMakeBorder(segmentation, this->padded_segmentation_, pad_top, pad_bottom, pad_left,
                           pad_right, cv::BORDER_CONSTANT | cv::BORDER_ISOLATED, cv::Scalar(255));
        segmentation = this->padded_segmentation_;
    }
    frame.pad_top_ = pad_top;
    frame.pad_left_ = pad_left;
    frame.padded_ = padded;
    return Status::kOk;
}

void CpuDetector::Impl::prepare_frame_pyramid(const cv::Mat& image, const CandidateImage& frame) {
    this->pyramid_.resize(static_cast<std::size_t>(frame.pyramid_levels_) + 1U);
    this->pyramid_sizes_.resize(this->pyramid_.size());
    this->pyramid_[0] = image;
    this->pyramid_sizes_[0] = image.size();
    for (std::size_t level = 1U; level < this->pyramid_.size(); ++level) {
        const cv::Size previous = this->pyramid_sizes_[level - 1U];
        this->pyramid_sizes_[level] = cv::Size((previous.width + 1) / 2, (previous.height + 1) / 2);
    }
    auto& scales = this->frame_candidates_.pyramid_scales_;
    scales.clear();
    if (this->config_.use_aruco3_detection_) {
        for (const auto& size : this->pyramid_sizes_)
            scales.push_back(static_cast<float>(size.width) / frame.unpadded_size_.width);
    } else {
        scales.push_back(1.0F);
    }
    this->built_level_ = 0U;
    if (!this->options_.reuse_pyramid_) {
        this->pyramid_.clear();
        cv::buildPyramid(image, this->pyramid_, frame.pyramid_levels_);
        this->built_level_ = static_cast<std::size_t>(frame.pyramid_levels_);
    }
}

bool CpuDetector::Impl::prepare_candidate_masks(CandidateImage& frame,
                                                detail::CpuRegionProposals*& prior) {
    if (this->options_.sampled_square_stride_px_ != 0) {
        // A matching mask alone cannot validate the source-pixel border and edge fits.
        prior = nullptr;
        auto local = apriltag_small_cpu::detail::local_contour_config({});
        local.sample_stride_px_ = this->options_.sampled_square_stride_px_;
        frame.pixels_ = this->sampled_mask_.build_components(frame.pixels_, local);
        return false;
    }
    const cv::Mat& segmentation = frame.pixels_;
    // Padded and source-resolution searches can consult additional native pixels.
    if (frame.bracket_ || frame.box_step_ || frame.padded_ || frame.use_local_components_ ||
        this->options_.decode_at_source_resolution_ || segmentation.isSubmatrix() ||
        !segmentation.isContinuous())
        prior = nullptr;
    if (prior && prior->matches(segmentation)) {
        return true;
    }
    this->build_candidate_masks(frame);
    return false;
}

void CpuDetector::Impl::build_candidate_masks(const CandidateImage& frame) {
    const cv::Mat& segmentation = frame.pixels_;
    if (frame.use_local_components_) {
        detail::local_component_mask(segmentation, this->options_.local_component_min_transitions_,
                                     this->options_.local_component_contrast_,
                                     static_cast<int>(this->config_.adaptive_thresh_constant_),
                                     this->active_component_tiles_, this->component_bits_);
    } else if (frame.bracket_) {
        return;
    } else if (this->options_.multiwindow_threshold_) {
        this->threshold_workspace_.apply(segmentation, this->windows_,
                                         this->config_.adaptive_thresh_constant_, &this->binary_,
                                         this->options_.threshold_parallel_min_pixels_,
                                         this->options_.threshold_max_prefix_bytes_);
    } else {
        const auto threshold_windows = [&](const cv::Range& range) {
            for (int index = range.start; index < range.end; ++index) {
                const std::size_t w = static_cast<std::size_t>(index);
                cv::adaptiveThreshold(segmentation, this->binary_[w], 255.0,
                                      cv::ADAPTIVE_THRESH_MEAN_C, cv::THRESH_BINARY_INV,
                                      this->windows_[w], this->config_.adaptive_thresh_constant_);
            }
        };
        const cv::Range range(0, static_cast<int>(this->windows_.size()));
        if (this->options_.parallel_windows_ && cv::getNumThreads() > 1) {
            cv::parallel_for_(range, threshold_windows);
        } else {
            threshold_windows(range);
        }
    }
}

void CpuDetector::Impl::append_window_contours(std::size_t window, const cv::Mat& mask,
                                               std::vector<std::vector<cv::Point2f>>& quads,
                                               std::vector<std::vector<cv::Point>>& paths) {
    if (this->options_.simple_contours_) {
        find_compact_quad_candidates(mask, this->config_, quads, paths);
    } else if (this->options_.filtered_contours_) {
        this->contour_workspaces_[window].append(
                mask, this->config_, quads, paths,
                this->options_.packed_contour_transition_fraction_);
    } else {
        find_quad_candidates(mask, this->config_, quads, paths);
    }
}

void CpuDetector::Impl::trace_threshold_windows(std::vector<std::vector<cv::Point2f>>& candidates,
                                                std::vector<std::vector<cv::Point>>& contours) {
    const bool parallel = this->options_.parallel_windows_ && cv::getNumThreads() > 1 &&
                          !this->options_.component_prefilter_ &&
                          !this->options_.component_candidates_;
    if (parallel) {
        std::vector<std::vector<std::vector<cv::Point2f>>> window_candidates(this->binary_.size());
        std::vector<std::vector<std::vector<cv::Point>>> window_contours(this->binary_.size());
        cv::parallel_for_(
                cv::Range(0, static_cast<int>(this->binary_.size())), [&](const cv::Range& range) {
                    for (int index = range.start; index < range.end; ++index) {
                        const std::size_t w = static_cast<std::size_t>(index);
                        this->append_window_contours(w, this->binary_[w], window_candidates[w],
                                                     window_contours[w]);
                    }
                });
        // Keep the serial window order, including ties in the later stable perimeter sort.
        for (std::size_t w = 0; w < this->binary_.size(); ++w) {
            candidates.insert(candidates.end(),
                              std::make_move_iterator(window_candidates[w].begin()),
                              std::make_move_iterator(window_candidates[w].end()));
            contours.insert(contours.end(), std::make_move_iterator(window_contours[w].begin()),
                            std::make_move_iterator(window_contours[w].end()));
        }
    } else {
        for (std::size_t w = 0; w < this->binary_.size(); ++w) {
            const cv::Mat& binary = this->binary_[w];
            const cv::Mat filtered = this->options_.component_prefilter_
                                             ? this->prefilter_components(binary)
                                             : binary;
            if (this->options_.component_candidates_) {
                this->component_candidates_.append(filtered, this->config_,
                                                   this->options_.component_edge_band_px_,
                                                   candidates, contours);
            } else {
                this->append_window_contours(w, filtered, candidates, contours);
            }
        }
    }
}

void CpuDetector::Impl::trace_sampled_squares(const cv::Mat& image, const cv::Mat& mask,
                                              std::vector<std::vector<cv::Point2f>>& candidates) {
    namespace sampled = apriltag_small_cpu::detail;
    const apriltag_small_cpu::Config config;
    const int stride = this->options_.sampled_square_stride_px_;
    const int side = this->dictionary_.markerSize + 2 * this->config_.marker_border_bits_;
    const auto& quads =
            this->sampled_quads_.extract(mask, stride, this->options_.local_component_min_side_,
                                         config.polygon_tolerance_ratio_);
    for (const auto& quad : quads) {
        auto points =
                sampled::source_corners(quad, image.size(), {}, {stride, stride}, (stride - 1) / 2);
        if (!square_tag::supports_payload_border(
                    image, points, side, this->options_.sampled_square_minimum_ring_matches_,
                    this->options_.sampled_square_minimum_contrast_))
            continue;
        sampled::refine_quad(image, points, false);
        candidates.emplace_back(points.begin(), points.end());
    }
}

void CpuDetector::Impl::trace_candidates(const cv::Mat& image, const CandidateImage& frame,
                                         detail::CpuRegionProposals* prior, bool reuse,
                                         detail::DistantPrintRegions* native_regions,
                                         detail::RepeatedPrintProposals* repeated,
                                         std::vector<std::vector<cv::Point2f>>& candidates,
                                         std::vector<std::vector<cv::Point>>& contours) {
    const cv::Mat& segmentation = frame.pixels_;
    if (this->options_.sampled_square_stride_px_ != 0) {
        this->trace_sampled_squares(image, segmentation, candidates);
        // Source-resolution decoding does not need the original contour lengths.
        contours.resize(candidates.size());
        return;
    }
    if (reuse) {
        candidates = prior->quads_;
        contours = prior->contours_;
    } else if (frame.bracket_) {
        const auto& quads = this->exposure_candidates_.find(
                image, *this->options_.exposure_bracket_,
                this->dictionary_.markerSize + 2 * this->config_.marker_border_bits_,
                this->config_.marker_border_bits_, native_regions, repeated);
        candidates.reserve(candidates.size() + quads.size());
        contours.reserve(contours.size() + quads.size());
        for (const auto& quad : quads) {
            candidates.emplace_back(quad.begin(), quad.end());
            contours.emplace_back(quad.begin(), quad.end());
        }
    } else if (frame.use_local_components_) {
        apriltag_small_cpu::ComponentConfig proposals;
        proposals.minimum_quad_side_samples_ = this->options_.local_component_min_side_;
        proposals.maximum_quad_side_samples_ = this->options_.local_component_max_side_;
        this->local_components_.extract_packed(segmentation.size(), this->component_bits_,
                                               proposals, contours, nullptr);
        for (const auto& quad : contours)
            candidates.emplace_back(quad.begin(), quad.end());
        if (this->options_.coarse_components_) {
            const float center = (frame.box_step_ - 2) / 2 + .5F;
            const cv::Point2f origin(center - frame.box_step_ * frame.pad_left_,
                                     center + frame.box_step_ * (frame.trim_top_ - frame.pad_top_));
            this->coarse_components_.append(image, segmentation, frame.box_step_, origin,
                                            *this->options_.coarse_components_,
                                            this->options_.local_component_max_side_, candidates,
                                            contours);
        }
    } else {
        this->trace_threshold_windows(candidates, contours);
    }
    if (prior && !reuse) {
        prior->pixels_.release();
        prior->quads_ = candidates;
        prior->contours_ = contours;
        frame.pixels_.copyTo(prior->pixels_);
    }
    restore_candidate_rows(frame, candidates, contours);
}

void CpuDetector::Impl::refine_full_level(const cv::Mat& level, cv::Size size, int window,
                                          cv::InputOutputArray subpix_corners,
                                          std::vector<cv::Point2f>& corners,
                                          DecodeWorkspace& workspace) const {
    if (this->options_.cached_refinement_) {
        workspace.full_refinement_sizes_[0] = size;
        workspace.sparse_.refine(level, workspace.full_refinement_sizes_, 0, &corners, window,
                                 this->config_.corner_refinement_max_iterations_,
                                 this->config_.corner_refinement_min_accuracy_px_);
    } else {
        cv::cornerSubPix(level, subpix_corners, cv::Size(window, window), cv::Size(-1, -1),
                         cv::TermCriteria(cv::TermCriteria::MAX_ITER | cv::TermCriteria::EPS,
                                          this->config_.corner_refinement_max_iterations_,
                                          this->config_.corner_refinement_min_accuracy_px_));
    }
}

void CpuDetector::Impl::refine_pyramid_corners(const CandidateImage& frame,
                                               std::vector<cv::Point2f>& corners,
                                               DecodeWorkspace& workspace) const {
    if (this->sparse_active_ && workspace.sparse_epoch_ != this->frame_epoch_) {
        workspace.sparse_.reset(this->options_.sparse_tile_side_px_,
                                this->options_.sparse_full_level_ratio_);
        workspace.sparse_epoch_ = this->frame_epoch_;
    }
    const float initial =
            static_cast<float>(
                    this->pyramid_sizes_[static_cast<std::size_t>(frame.closest_level_)].width) /
            static_cast<float>(frame.unpadded_size_.width);
    cv::Mat matrix(corners);
    if (initial != 1.0F) {
        matrix *= static_cast<double>(initial);
    }
    for (int p = frame.closest_level_ - 1; p >= 0; --p) {
        matrix *= 2.0;
        const cv::Size level_size = this->pyramid_sizes_[static_cast<std::size_t>(p)];
        const int window = std::max(level_size.width, level_size.height) > 1080 ? 5 : 3;
        if (this->sparse_active_) {
            workspace.sparse_.refine(this->pyramid_[0], this->pyramid_sizes_, p, &corners, window,
                                     this->config_.corner_refinement_max_iterations_,
                                     this->config_.corner_refinement_min_accuracy_px_);
        } else {
            this->refine_full_level(this->pyramid_[static_cast<std::size_t>(p)], level_size, window,
                                    matrix, corners, workspace);
        }
    }
}

void CpuDetector::Impl::refine_source_corners(const cv::Mat& image,
                                              std::vector<cv::Point2f>& corners,
                                              DecodeWorkspace& workspace) const {
    const float module = average_module_size(corners, this->dictionary_.markerSize,
                                             this->config_.marker_border_bits_);
    const int window = std::min(
            this->config_.corner_refinement_win_size_px_,
            std::max(1, cvRound(static_cast<float>(
                                        this->config_.relative_corner_refinement_win_size_) *
                                module)));
    this->refine_full_level(image, image.size(), window, corners, corners, workspace);
}

void CpuDetector::Impl::refine_decoded_grid(const cv::Mat& image, int id, float rim_fit_side_px,
                                            std::vector<cv::Point2f>& corners,
                                            DecodeWorkspace& workspace) {
    if (this->options_.decoded_grid_radius_px_ != 0 &&
        needs_decoded_grid_fit(corners, rim_fit_side_px)) {
        auto fitted = corners;
        int verified_id = -1, rotation = -1;
        const auto grid_fit = this->options_.dense_decoded_grid_ ? detail::fit_dense_decoded_grid
                                                                 : detail::fit_decoded_grid;
        if (grid_fit(image, this->decoded_grids_[id], this->options_.decoded_grid_radius_px_,
                     fitted) &&
            this->identify_one(fitted, image, 1.0F, &verified_id, &rotation, workspace, 0) &&
            verified_id == id && rotation == 0) {
            corners.swap(fitted);
        }
    }
}

const std::vector<std::size_t>& CpuDetector::Impl::accepted_candidates(std::size_t count) {
    const auto& valid = this->frame_candidates_.valid_;
    auto& accepted = this->frame_candidates_.accepted_;
    accepted.clear();
    accepted.reserve(count);
    for (std::size_t v = 0; v < count; ++v) {
        if (valid[v] != 0U) {
            accepted.push_back(v);
        }
    }
    return accepted;
}

void CpuDetector::Impl::refine_detections(const cv::Mat& image, const CandidateImage& frame,
                                          const std::vector<CandidateNode>& nodes,
                                          float rim_fit_side_px, CpuResult& result) {
    auto& scratch = this->frame_candidates_;
    const auto& ids = scratch.ids_;
    const auto& rotations = scratch.rotations_;
    const std::size_t count = nodes.size();
    const auto& accepted = this->accepted_candidates(count);
    result.ids_.resize(accepted.size());
    result.corners_.resize(accepted.size());
    if (!accepted.empty() && this->config_.use_aruco3_detection_ && !this->sparse_active_) {
        this->ensure_level(static_cast<std::size_t>(frame.closest_level_));
    }
    const bool parallel_refine = this->parallel_candidates(accepted.size());
    const auto refine_batch = [&](const cv::Range& range) {
        DecodeWorkspace& workspace =
                parallel_refine ? this->parallel_workspaces_.getRef() : this->serial_workspace_;
        for (int index = range.start; index < range.end; ++index) {
            const std::size_t destination = static_cast<std::size_t>(index);
            const std::size_t v = accepted[destination];
            std::vector<cv::Point2f> corners = nodes[v].corners_;
            square_tag::orient_decoded_corners(corners, rotations[v]);
            if (this->config_.use_aruco3_detection_ &&
                this->options_.sampled_square_stride_px_ == 0) {
                this->refine_pyramid_corners(frame, corners, workspace);
            } else if (this->config_.corner_refine_method_ == CornerRefineMethod::kSubpix) {
                this->refine_source_corners(image, corners, workspace);
            }
            this->refine_decoded_grid(image, ids[v], rim_fit_side_px, corners, workspace);
            result.ids_[destination] = ids[v];
            result.corners_[destination] = std::move(corners);
        }
    };
    const cv::Range refine_range(0, static_cast<int>(accepted.size()));
    if (parallel_refine) {
        cv::parallel_for_(refine_range, refine_batch, cv::getNumThreads());
    } else {
        refine_batch(refine_range);
    }
    result.rejected_count_ = count - result.ids_.size();
}

Status CpuDetector::Impl::validate_pass(const cv::Mat& image, const CpuResult* out,
                                        std::string* out_message) const {
    if (out == nullptr) {
        message(out_message, "result must not be null");
        return Status::kInvalidArgument;
    }
    if (!this->initialized_) {
        message(out_message, "initialize() has not been called");
        return Status::kNotInitialized;
    }
    if (!detail::has_gray8_rows(image)) {
        message(out_message,
                "image must be nonempty CV_8UC1, with valid stride, sides <=65536 and at most "
                "INT_MAX pixels");
        return Status::kInvalidImage;
    }
    if (!detail::has_complete_gray8_storage(image)) {
        message(out_message, "image storage must cover all visible bytes of each Gray8 row");
        return Status::kInvalidImage;
    }
    return Status::kOk;
}

void CpuDetector::Impl::begin_frame(const cv::Mat& image) {
    ++this->frame_epoch_;
    if (this->frame_epoch_ == 0U) {
        this->parallel_workspaces_.cleanup();
        this->serial_workspace_.sparse_epoch_ = 0U;
        ++this->frame_epoch_;
    }
    this->sparse_active_ = this->options_.sparse_pyramid_ && this->config_.use_aruco3_detection_ &&
                           !image.isSubmatrix();
}

std::vector<CandidateNode> CpuDetector::Impl::group_candidate_nodes(
        const CandidateImage& frame, std::vector<std::vector<cv::Point2f>>& candidates,
        std::vector<std::vector<cv::Point>>& contours, CpuStageTimes& times,
        Clock::time_point trace_start) {
    for (std::vector<cv::Point2f>& candidate : candidates) {
        reorder_corners(candidate);
    }
    const bool profile = this->options_.profile_stages_;
    Clock::time_point group_start{};
    finish_stage(times.trace_ms_, profile, trace_start, &group_start);
    // Test group bounds in the coordinates used for extraction. A fitted
    // padded contour may be just outside the source while another member is visible.
    const cv::Size group_size = frame.padded_ ? frame.pixels_.size() : frame.unpadded_size_;
    std::vector<CandidateNode> nodes =
            this->options_.spatial_grouping_
                    ? detail::filter_spatial_candidates(group_size, candidates, contours,
                                                        this->config_, this->dictionary_.markerSize)
                    : filter_too_close_candidates(group_size, candidates, contours, this->config_,
                                                  this->dictionary_.markerSize);
    finish_stage(times.group_ms_, profile, group_start);
    if (this->sparse_active_ && !this->sparse_work_is_smaller(nodes, frame.closest_level_)) {
        this->sparse_active_ = false;
    }
    return nodes;
}

Status CpuDetector::Impl::detect_pass(const cv::Mat& image, CpuResult* out,
                                      std::string* out_message, unsigned edge_mask,
                                      detail::DistantPrintRegions* native_regions,
                                      detail::RepeatedPrintProposals* repeated,
                                      detail::CpuRegionProposals* prior, float rim_fit_side_px) {
    const Status validated = this->validate_pass(image, out, out_message);
    if (validated != Status::kOk) {
        return validated;
    }
    try {
        CpuResult result;
        this->begin_frame(image);
        const bool profile = this->options_.profile_stages_;
        Clock::time_point start = profile ? Clock::now() : Clock::time_point{};
        CandidateImage frame;
        const Status prepared = this->prepare_candidate_image(image, edge_mask, frame, out_message);
        if (prepared != Status::kOk) {
            return prepared;
        }
        if (frame.pixels_.empty()) {
            *out = std::move(result);
            return Status::kOk;
        }
        this->prepare_frame_pyramid(image, frame);
        finish_stage(result.stage_times_.preprocess_ms_, profile, start, &start);
        frame.use_local_components_ = this->options_.local_component_min_transitions_ != 0 &&
                                      frame.pixels_.rows < 32768 && frame.pixels_.cols < 32768;
        const bool reuse = this->prepare_candidate_masks(frame, prior);
        finish_stage(result.stage_times_.threshold_ms_, profile, start, &start);
        std::vector<std::vector<cv::Point2f>> candidates;
        std::vector<std::vector<cv::Point>> contours;
        this->trace_candidates(image, frame, prior, reuse, native_regions, repeated, candidates,
                               contours);
        result.candidate_count_ = candidates.size();
        auto nodes = this->group_candidate_nodes(frame, candidates, contours, result.stage_times_,
                                                 start);
        finish_stage(result.stage_times_.candidates_ms_, profile, start, &start);
        align_candidate_coordinates(frame, image.cols, nodes);
        this->decode_candidates(nodes, image, frame.unpadded_size_.width);
        finish_stage(result.stage_times_.decode_ms_, profile, start, &start);
        this->refine_detections(image, frame, nodes, rim_fit_side_px, result);
        finish_stage(result.stage_times_.refine_ms_, profile, start);
        this->pyramid_[0].release();
        *out = std::move(result);
        return Status::kOk;
    } catch (const std::exception& error) {
        if (!this->pyramid_.empty()) {
            this->pyramid_[0].release();
        }
        message(out_message, std::string("CPU detection: ") + error.what());
        return Status::kInvalidImage;
    }
}

CpuDetector::CpuDetector() : impl_(std::make_unique<Impl>()) {}
CpuDetector::~CpuDetector() = default;
CpuDetector::CpuDetector(CpuDetector&&) noexcept = default;
CpuDetector& CpuDetector::operator=(CpuDetector&&) noexcept = default;
Status CpuDetector::initialize(const std::string& name, const DetectorConfig& config,
                               std::string* out_message, const CpuOptions& options) {
    if (!this->impl_) {
        this->impl_ = std::make_unique<Impl>();
    }
    this->impl_->invalidate_prepared_masks();
    return this->impl_->initialize(name, config, out_message, options);
}
Status CpuDetector::detect(const cv::Mat& image, CpuResult* out, std::string* out_message) {
    return this->detect_with_regions(image, out, out_message, nullptr);
}
Status CpuDetector::detect_with_regions(const cv::Mat& image, CpuResult* out,
                                        std::string* out_message,
                                        detail::DistantPrintRegions* native_regions,
                                        detail::RepeatedPrintProposals* repeated,
                                        detail::CpuRegionProposals* prior, float rim_fit_side_px) {
    if (!this->impl_) {
        message(out_message,
                out == nullptr ? "result must not be null" : "initialize() has not been called");
        return out == nullptr ? Status::kInvalidArgument : Status::kNotInitialized;
    }
    return this->impl_->detect_guarded(image, out, out_message, native_regions, repeated, prior,
                                       rim_fit_side_px);
}
}  // namespace aruco3cuda::cpu
