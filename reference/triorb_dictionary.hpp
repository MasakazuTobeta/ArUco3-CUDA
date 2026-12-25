// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <opencv2/objdetect/aruco_dictionary.hpp>

#include "../src/dictionary/triorb.hpp"
#include "aruco3cuda/triorb_render.hpp"

namespace aruco3cuda::triorb {
/// Convert the shared canonical words using OpenCV's own rotation and byte layout.
/// @return Dictionary with 512 markers and one correctable bit.
/// Ownership: OpenCV reference-counted storage. Synchronization: Synchronous host call.
/// Example input: No arguments. Example output: A 6x6 dictionary.
inline cv::aruco::Dictionary opencv_dictionary() {
    cv::Mat bytes;
    auto bits = cv::Mat(6, 6, CV_8UC1);
    for (const auto code : kCodes) {
        for (int i = 0; i < 36; ++i) {
            bits.data[i] = static_cast<std::uint8_t>((code >> i) & 1U);
        }
        bytes.push_back(cv::aruco::Dictionary::getByteListFromBits(bits));
    }
    return cv::aruco::Dictionary(bytes, 6, kCorrectionBits);
}

/// Render a validated Arc ID with its one-cell black border and no quiet zone.
/// @param id Marker ID in [0, 511].
/// @param side Width of the square in pixels.
/// @return Grayscale marker image.
/// Ownership: OpenCV reference-counted storage. Synchronization: Synchronous host call.
/// Example input: id=0, side=96. Example output: 96x96 CV_8UC1 image.
inline cv::Mat render(int id, int side) {
    const auto code = kCodes.at(static_cast<std::size_t>(id));
    auto image = cv::Mat(side, side, CV_8UC1);
    for (int y = 0; y < side; ++y) {
        auto* row = image.ptr<std::uint8_t>(y);
        for (int x = 0; x < side; ++x) {
            row[x] = white_pixel(code, x, y, side) ? 255U : 0U;
        }
    }
    return image;
}
}  // namespace aruco3cuda::triorb
