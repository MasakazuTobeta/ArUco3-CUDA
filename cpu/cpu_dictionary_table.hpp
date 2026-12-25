// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <map>
#include <opencv2/objdetect/aruco_dictionary.hpp>
#include <optional>
#include <string>

#include "../reference/triorb_dictionary.hpp"

namespace aruco3cuda::cpu::detail {
/// List the OpenCV predefined dictionaries supported by the CPU detector.
/// @return The name-to-OpenCV-enumeration lookup table.
/// Ownership: Static read-only storage. Synchronization: Thread-safe initialization.
/// Example input: No arguments. Example output: A map containing DICT_4X4_50.
inline const std::map<std::string, int>& dictionary_table() {
    static const std::map<std::string, int> kTable = {
            {"DICT_4X4_50", cv::aruco::DICT_4X4_50},
            {"DICT_4X4_100", cv::aruco::DICT_4X4_100},
            {"DICT_4X4_250", cv::aruco::DICT_4X4_250},
            {"DICT_4X4_1000", cv::aruco::DICT_4X4_1000},
            {"DICT_5X5_50", cv::aruco::DICT_5X5_50},
            {"DICT_5X5_100", cv::aruco::DICT_5X5_100},
            {"DICT_5X5_250", cv::aruco::DICT_5X5_250},
            {"DICT_5X5_1000", cv::aruco::DICT_5X5_1000},
            {"DICT_6X6_50", cv::aruco::DICT_6X6_50},
            {"DICT_6X6_100", cv::aruco::DICT_6X6_100},
            {"DICT_6X6_250", cv::aruco::DICT_6X6_250},
            {"DICT_6X6_1000", cv::aruco::DICT_6X6_1000},
            {"DICT_7X7_50", cv::aruco::DICT_7X7_50},
            {"DICT_7X7_100", cv::aruco::DICT_7X7_100},
            {"DICT_7X7_250", cv::aruco::DICT_7X7_250},
            {"DICT_7X7_1000", cv::aruco::DICT_7X7_1000},
            {"DICT_APRILTAG_36h11", cv::aruco::DICT_APRILTAG_36h11},
            {"DICT_ARUCO_ORIGINAL", cv::aruco::DICT_ARUCO_ORIGINAL},
            {"DICT_ARUCO_MIP_36h12", cv::aruco::DICT_ARUCO_MIP_36h12},
    };
    return kTable;
}

/// Load the same dictionary for the CPU detector and its OpenCV oracle.
/// @param name Exact dictionary name, borrowed for the call.
/// @return Dictionary or an empty optional for an unknown name.
/// Ownership: OpenCV reference-counted storage. Synchronization: Synchronous host call.
/// Example input: DICT_TRIORB_512. Example output: The 512-entry TriOrb Arc dictionary.
inline std::optional<cv::aruco::Dictionary> resolve_dictionary(const std::string& name) {
    if (const auto* family = triorb::find_family(name))
        return triorb::opencv_dictionary(*family);
    const auto found = dictionary_table().find(name);
    if (found == dictionary_table().end())
        return std::nullopt;
    return cv::aruco::getPredefinedDictionary(found->second);
}
}  // namespace aruco3cuda::cpu::detail
