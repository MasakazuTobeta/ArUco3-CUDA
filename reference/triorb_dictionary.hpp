// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <opencv2/objdetect/aruco_dictionary.hpp>
#include <stdexcept>

#include "../src/dictionary/triorb.hpp"
#include "aruco3cuda/triorb_render.hpp"

namespace aruco3cuda::triorb {
/// Convert the shared canonical words using OpenCV's own rotation and byte layout.
/// @param family Selected Arc dictionary, defaulting to the original 6x6 payload.
/// @return Dictionary with the selected markers and one correctable bit.
/// Ownership: OpenCV reference-counted storage. Synchronization: Synchronous host call.
/// Example input: No arguments. Example output: A 6x6 dictionary.
inline cv::aruco::Dictionary opencv_dictionary(const Family& family = kFamilies[1]) {
    cv::Mat bytes;
    auto bits = cv::Mat(family.bits_, family.bits_, CV_8UC1);
    for (int id = 0; id < family.count_; ++id) {
        const auto code = family.codes_[id];
        for (int i = 0; i < family.bits_ * family.bits_; ++i) {
            bits.data[i] = static_cast<std::uint8_t>((code >> i) & 1U);
        }
        bytes.push_back(cv::aruco::Dictionary::getByteListFromBits(bits));
    }
    return cv::aruco::Dictionary(bytes, family.bits_, kCorrectionBits);
}

/// Render a validated Arc ID with its one-cell black border and no quiet zone.
/// @param id Zero-based marker ID within the selected family.
/// @param side Width of the square in pixels.
/// @param family Selected Arc dictionary, defaulting to the original 6x6 payload.
/// @return Grayscale marker image.
/// Ownership: OpenCV reference-counted storage. Synchronization: Synchronous host call.
/// Example input: id=0, side=96. Example output: 96x96 CV_8UC1 image.
inline cv::Mat render(int id, int side, const Family& family = kFamilies[1]) {
    if (id < 0 || id >= family.count_)
        throw std::out_of_range("TriOrb Arc marker ID");
    const auto code = family.codes_[id];
    auto image = cv::Mat(side, side, CV_8UC1);
    for (int y = 0; y < side; ++y) {
        auto* row = image.ptr<std::uint8_t>(y);
        for (int x = 0; x < side; ++x) {
            row[x] = white_pixel(code, x, y, side, family.bits_) ? 255U : 0U;
        }
    }
    return image;
}
}  // namespace aruco3cuda::triorb
