// SPDX-License-Identifier: Apache-2.0
#include <gtest/gtest.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>

#include "aruco3cuda/workspace.hpp"
#include "square_tag_frame_change.cuh"

namespace {
using aruco3cuda::square_tag::DeviceGrayImage;
using aruco3cuda::square_tag::FrameChange;

TEST(VideoFrameChangeTest, disjoint_odd_tiles_and_sparse_reference_updates) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        GTEST_SKIP();
    constexpr int kWidth = 257;
    constexpr int kHeight = 141;
    constexpr int kPitch = 263;
    constexpr int kBytes = kPitch * kHeight + 1;
    aruco3cuda::Workspace storage;
    ASSERT_EQ(storage.ensure_capacity(2 * kBytes + 256, aruco3cuda::MemorySpace::kManaged),
              aruco3cuda::Status::kOk);
    void* first = nullptr;
    void* second = nullptr;
    ASSERT_EQ(storage.allocate(kBytes, 1, &first), aruco3cuda::Status::kOk);
    ASSERT_EQ(storage.allocate(kBytes, 1, &second), aruco3cuda::Status::kOk);
    auto* a = static_cast<std::uint8_t*>(first);
    auto* b = static_cast<std::uint8_t*>(second) + 1;
    for (int y = 0; y < kHeight; ++y) {
        std::fill_n(a + y * kPitch, kPitch, 17);
        std::fill_n(b + y * kPitch, kPitch, 231);
        std::fill_n(a + y * kPitch, kWidth, 175);
        std::fill_n(b + y * kPitch, kWidth, 175);
    }
    const DeviceGrayImage prior{a, kPitch, kWidth, kHeight};
    const DeviceGrayImage current{b, kPitch, kWidth, kHeight};
    FrameChange reference;
    ASSERT_EQ(reference.reserve(kWidth, kHeight), cudaSuccess);
    ASSERT_EQ(reference.remember(prior, nullptr), cudaSuccess);
    const auto probe = [&] {
        ASSERT_EQ(reference.probe_region(current, 0, nullptr), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    };
    ASSERT_NO_FATAL_FAILURE(probe());
    EXPECT_FALSE(reference.changed());

    auto& top_left = b[2 * kPitch + 2];
    auto& bottom_right = b[(kHeight - 1) * kPitch + kWidth - 1];
    top_left = 111;
    bottom_right = 110;
    ASSERT_NO_FATAL_FAILURE(probe());
    using aruco3cuda::square_tag::ChangedRegion;
    std::vector<ChangedRegion> changes;
    const auto crops = reference.regions(8, .30, 3, &changes);
    ASSERT_EQ(crops.size(), 2U);
    ASSERT_EQ(changes.size(), 2U);
    EXPECT_EQ(changes.front().right, 32);
    EXPECT_EQ(changes.back().right, kWidth);
    EXPECT_EQ(changes.back().bottom, kHeight);
    EXPECT_TRUE(reference.regions(8, .30, 3, nullptr, 1).empty());
    EXPECT_TRUE(reference.regions(64, .01).empty());

    ASSERT_EQ(reference.remember_region(current, crops.front(), nullptr), cudaSuccess);
    ASSERT_NO_FATAL_FAILURE(probe());
    EXPECT_EQ(reference.regions(8, .30).size(), 1U);
    EXPECT_EQ(reference.region().right, kWidth);
    top_left = 175;
    ASSERT_NO_FATAL_FAILURE(probe());
    EXPECT_EQ(reference.regions(8, .30).size(), 2U);
}

TEST(VideoFrameChangeTest, translation_matches_visible_overlap_and_marks_exposed_strip) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        GTEST_SKIP();
    constexpr int kWidth = 233;
    constexpr int kHeight = 159;
    constexpr int kPitch = 239;
    constexpr int kBytes = kPitch * kHeight;
    aruco3cuda::Workspace storage;
    ASSERT_EQ(storage.ensure_capacity(2 * kBytes + 256, aruco3cuda::MemorySpace::kManaged),
              aruco3cuda::Status::kOk);
    void* first = nullptr;
    void* second = nullptr;
    ASSERT_EQ(storage.allocate(kBytes, 1, &first), aruco3cuda::Status::kOk);
    ASSERT_EQ(storage.allocate(kBytes, 1, &second), aruco3cuda::Status::kOk);
    auto* a = static_cast<std::uint8_t*>(first);
    auto* b = static_cast<std::uint8_t*>(second);
    std::mt19937 random(4099);
    for (int i = 0; i < kBytes; ++i)
        a[i] = static_cast<std::uint8_t>(random());
    const DeviceGrayImage prior{a, kPitch, kWidth, kHeight};
    const DeviceGrayImage current{b, kPitch, kWidth, kHeight};
    FrameChange reference;
    ASSERT_EQ(reference.reserve(kWidth, kHeight), cudaSuccess);
    ASSERT_EQ(reference.remember(prior, nullptr), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    constexpr int kMoves[][2] = {{-7, 0}, {0, 5}, {3, -4}};
    for (const auto& move : kMoves) {
        std::fill_n(b, kBytes, 183);
        for (int y = 0; y < kHeight; ++y) {
            for (int x = 0; x < kWidth; ++x) {
                const int source_x = x - move[0], source_y = y - move[1];
                if (source_x >= 0 && source_x < kWidth && source_y >= 0 && source_y < kHeight)
                    b[y * kPitch + x] = a[source_y * kPitch + source_x];
            }
        }
        ASSERT_EQ(reference.estimate_translation(current, 10, nullptr), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
        const auto shift = reference.translation();
        EXPECT_TRUE(shift.reliable);
        EXPECT_EQ(shift.x, move[0]);
        EXPECT_EQ(shift.y, move[1]);
        ASSERT_EQ(reference.probe_region(current, 0, nullptr, shift), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
        const auto bounds = reference.region();
        if (move[1] == 0) {
            EXPECT_GE(bounds.left, kWidth - 32);
            EXPECT_EQ(bounds.right, kWidth);
        } else if (move[0] == 0) {
            EXPECT_EQ(bounds.top, 0);
            EXPECT_EQ(bounds.bottom, 32);
        } else {
            EXPECT_TRUE(reference.regions(0, .30).empty());
        }
    }
    std::fill_n(b, kBytes, 183);
    ASSERT_EQ(reference.estimate_translation(current, 10, nullptr), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    EXPECT_FALSE(reference.translation().reliable);
}
}  // namespace
