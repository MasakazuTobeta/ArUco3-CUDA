// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <opencv2/core.hpp>

namespace aruco3cuda::cpu::detail {
/// A sampled camera reference from a native, low-contrast field. It selects
/// the ordinary full-frame tag reader, which decodes the current image.
/// Ownership: owns the sampled reference. Synchronization: synchronous; serialize calls per
/// instance. This applies to all public member functions. Example input: a uniform 64×64 frame.
/// Example output: an active reference.
class SmallFieldReference {
public:
    void reset() noexcept { size_ = {}; }
    bool active() const noexcept { return !size_.empty(); }

    /// Replace the reference if the field is locally flat.
    /// @param gray Native Gray8 image.
    /// @return True when a reference was stored.
    /// Example input: a uniform 64×64 image. Example output: true.
    bool capture(const cv::Mat& gray) {
        reset();
        if (gray.cols < 16 || gray.rows < 16)
            return false;
        for (int y = 0; y < gray.rows; y += 8) {
            for (int x = 0; x < gray.cols; x += 8) {
                const int base = gray.ptr<uchar>(y)[x];
                if ((x && std::abs(base - gray.ptr<uchar>(y)[x - 1]) > 1) ||
                    (y && std::abs(base - gray.ptr<uchar>(y - 1)[x]) > 1))
                    return false;
                for (int row = y; row < std::min(y + 8, gray.rows); ++row) {
                    const auto* pixels = gray.ptr<uchar>(row);
                    for (int col = x; col < std::min(x + 8, gray.cols); ++col)
                        if (std::abs(pixels[col] - base) > 3)
                            return false;
                }
            }
        }
        size_ = gray.size();
        sample(gray, [&](int i, int value) { reference_[i] = static_cast<uchar>(value); });
        return true;
    }

    /// Compare current samples against the stored field.
    /// @param gray Current Gray8 image.
    /// @param difference Allowed absolute luma difference per sample.
    /// @return True if the image dimensions match and few samples exceed the tolerance.
    /// Example input: the captured frame and zero tolerance. Example output: true.
    bool matches(const cv::Mat& gray, int difference) const {
        if (gray.size() != size_)
            return false;
        int changed = 0;
        sample(gray,
               [&](int i, int value) { changed += std::abs(value - reference_[i]) > difference; });
        return changed * 12 <= static_cast<int>(reference_.size());
    }

private:
    template <typename Visit>
    static void sample(const cv::Mat& gray, Visit visit) {
        for (int row = 0; row < 16; ++row) {
            const auto* pixels = gray.ptr<uchar>((2 * row + 1) * gray.rows / 32);
            for (int col = 0; col < 16; ++col)
                visit(16 * row + col, pixels[(2 * col + 1) * gray.cols / 32]);
        }
    }
    cv::Size size_;
    std::array<uchar, 256> reference_{};
};
}  // namespace aruco3cuda::cpu::detail
