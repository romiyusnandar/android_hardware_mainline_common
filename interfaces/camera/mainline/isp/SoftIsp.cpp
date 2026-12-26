/*
 * SPDX-FileCopyrightText: The LineageOS Project
 * SPDX-License-Identifier: Apache-2.0
 */

#define LOG_TAG "MainlineCamera_Isp"

#include "isp/SoftIsp.h"

#include <algorithm>
#include <cmath>
#include <thread>

#include <android-base/logging.h>
#include <libyuv/convert.h>

namespace aidl::android::hardware::camera::mainline {

namespace {

// Statistics come from every kStatsStep-th 2x2 block in both directions.
constexpr uint32_t kStatsStep = 4;
// Samples at or above this fraction of the white level count as clipped.
constexpr double kClipped = 0.95;
// Linear internal precision (10-bit: 0..1023) before CCM and sRGB gamma.
constexpr int kLinearMax = 1023;

double SrgbGamma(double linear) {
    return linear <= 0.0031308 ? 12.92 * linear : 1.055 * std::pow(linear, 1.0 / 2.4) - 0.055;
}

const std::array<uint8_t, kLinearMax + 1>& GammaTable() {
    static const std::array<uint8_t, kLinearMax + 1> kGamma = [] {
        std::array<uint8_t, kLinearMax + 1> table;
        for (size_t i = 0; i < table.size(); ++i) {
            table[i] = static_cast<uint8_t>(
                    std::lround(255.0 * SrgbGamma(static_cast<double>(i) / kLinearMax)));
        }
        return table;
    }();
    return kGamma;
}

int Reflect(int i, int n) {
    return i < 0 ? -i : i >= n ? 2 * n - 2 - i : i;
}

}  // namespace

void SoftIsp::BuildLuts(const BayerFormat& bayer, const IspParams& params) {
    if (lut_params_ == params && lut_bits_ == bayer.bits) return;
    const int size = 1 << bayer.bits;
    const int white = size - 1;
    const int black = std::clamp(black_level_.value_or(16 << (bayer.bits - 8)), 0, white - 1);

    const double gains[4] = {params.red_gain * params.digital_gain, params.digital_gain,
                             params.digital_gain, params.blue_gain * params.digital_gain};
    for (int color = 0; color < 4; ++color) {
        auto& lut = luts_[color];
        lut.resize(size);
        const double scale = gains[color] / (white - black);
        for (int value = 0; value < size; ++value) {
            const double linear = std::clamp((value - black) * scale, 0.0, 1.0);
            lut[value] = static_cast<uint16_t>(std::lround(linear * kLinearMax));
        }
    }
    lut_params_ = params;
    lut_bits_ = bayer.bits;
}

bool SoftIsp::Process(const CaptureFormat& format, const CapturedFrame& frame,
                      const IspParams& params, I420Image* out) {
    stats_ = {};
    const auto bayer = GetBayerFormat(format.fourcc);
    if (!bayer.has_value() || frame.error || frame.planes.size() != 1 ||
        format.planes.size() != 1) {
        return false;
    }
    // Whole 2x2 blocks only.
    const uint32_t width = format.width & ~1u;
    const uint32_t height = format.height & ~1u;
    if (width < 2 || height < 2) return false;
    const uint32_t row_bytes = bayer->RowBytes(width);
    const uint32_t stride = std::max(format.planes[0].bytes_per_line, row_bytes);
    const size_t needed = static_cast<size_t>(stride) * (height - 1) + row_bytes;
    if (frame.planes[0].bytes_used < needed) {
        LOG(DEBUG) << "dropping short raw frame " << frame.sequence << " ("
                   << frame.planes[0].bytes_used << " of " << needed << " bytes)";
        return false;
    }

    BuildLuts(*bayer, params);
    const int white = (1 << bayer->bits) - 1;
    const int black = std::clamp(black_level_.value_or(16 << (bayer->bits - 8)), 0, white - 1);
    const int clipped = static_cast<int>(white * kClipped);

    mosaic_.resize(static_cast<size_t>(width) * height);

    const uint32_t num_threads = (height >= 256) ? 4 : 1;
    struct BandStats {
        double sums[4] = {};
        uint64_t samples = 0;
        uint64_t clipped_samples = 0;
    };
    std::vector<BandStats> band_stats(num_threads);

    auto run_unpack = [&](uint32_t t) {
        const uint32_t y_start = ((t * height) / num_threads) & ~1u;
        const uint32_t y_end =
                (t + 1 == num_threads) ? height : (((t + 1) * height) / num_threads) & ~1u;
        std::vector<uint16_t> row(width);
        BandStats local;
        for (uint32_t y = y_start; y < y_end; ++y) {
            UnpackBayerRow(*bayer, frame.planes[0].data + static_cast<size_t>(y) * stride, width,
                           row.data());
            uint16_t* dst = mosaic_.data() + static_cast<size_t>(y) * width;
            const auto& even = luts_[static_cast<int>(bayer->ColorAt(0, y))];
            const auto& odd = luts_[static_cast<int>(bayer->ColorAt(1, y))];
            for (uint32_t x = 0; x < width; x += 2) {
                dst[x] = even[row[x]];
                dst[x + 1] = odd[row[x + 1]];
            }

            if ((y / 2) % kStatsStep != 0) continue;
            for (uint32_t x = 0; x < width; x += 2 * kStatsStep) {
                for (uint32_t dx = 0; dx < 2; ++dx) {
                    const int value = row[x + dx];
                    local.sums[static_cast<int>(bayer->ColorAt(x + dx, y))] +=
                            std::max(value - black, 0);
                    local.clipped_samples += value >= clipped;
                    ++local.samples;
                }
            }
        }
        band_stats[t] = local;
    };

    if (num_threads == 1) {
        run_unpack(0);
    } else {
        std::vector<std::thread> workers;
        workers.reserve(num_threads - 1);
        for (uint32_t t = 1; t < num_threads; ++t) workers.emplace_back(run_unpack, t);
        run_unpack(0);
        for (auto& w : workers) w.join();
    }

    double sums[4] = {};
    uint64_t samples = 0;
    uint64_t clipped_samples = 0;
    for (const auto& bs : band_stats) {
        for (int c = 0; c < 4; ++c) sums[c] += bs.sums[c];
        samples += bs.samples;
        clipped_samples += bs.clipped_samples;
    }
    if (samples > 0) {
        // A quarter of the samples are red, a quarter blue, half green.
        const double range = white - black;
        const double quarter = samples / 4.0;
        stats_.valid = true;
        stats_.red = sums[static_cast<int>(BayerColor::kRed)] / quarter / range;
        stats_.blue = sums[static_cast<int>(BayerColor::kBlue)] / quarter / range;
        stats_.green = (sums[static_cast<int>(BayerColor::kGreenRed)] +
                        sums[static_cast<int>(BayerColor::kGreenBlue)]) /
                       (2 * quarter) / range;
        stats_.saturated = static_cast<double>(clipped_samples) / samples;
    }

    const int w = static_cast<int>(width);
    const int h = static_cast<int>(height);
    argb_.resize(static_cast<size_t>(width) * height * 4);
    out->Resize(w, h);
    out->full_range = false;

    const auto& gamma = GammaTable();
    std::vector<bool> band_ok(num_threads, true);

    auto run_demosaic_and_i420 = [&](uint32_t t) {
        const int y_start = static_cast<int>(((t * height) / num_threads) & ~1u);
        const int y_end = (t + 1 == num_threads)
                                  ? h
                                  : static_cast<int>((((t + 1) * height) / num_threads) & ~1u);
        for (int y = y_start; y < y_end; ++y) {
            const uint16_t* up = mosaic_.data() + static_cast<size_t>(Reflect(y - 1, h)) * w;
            const uint16_t* mid = mosaic_.data() + static_cast<size_t>(y) * w;
            const uint16_t* down = mosaic_.data() + static_cast<size_t>(Reflect(y + 1, h)) * w;
            uint8_t* dst = argb_.data() + static_cast<size_t>(y) * w * 4;
            for (int x = 0; x < w; ++x) {
                const int left = Reflect(x - 1, w);
                const int right = Reflect(x + 1, w);
                const int center = mid[x];
                const int horizontal = (mid[left] + mid[right] + 1) >> 1;
                const int vertical = (up[x] + down[x] + 1) >> 1;
                int r, g, b;
                switch (bayer->ColorAt(x, y)) {
                    case BayerColor::kRed:
                        r = center;
                        g = (mid[left] + mid[right] + up[x] + down[x] + 2) >> 2;
                        b = (up[left] + up[right] + down[left] + down[right] + 2) >> 2;
                        break;
                    case BayerColor::kBlue:
                        b = center;
                        g = (mid[left] + mid[right] + up[x] + down[x] + 2) >> 2;
                        r = (up[left] + up[right] + down[left] + down[right] + 2) >> 2;
                        break;
                    case BayerColor::kGreenRed:
                        g = center;
                        r = horizontal;
                        b = vertical;
                        break;
                    case BayerColor::kGreenBlue:
                    default:
                        g = center;
                        b = horizontal;
                        r = vertical;
                        break;
                }
                // Linear-space neutral-preserving Q8 3x3 CCM (row sums = 256)
                // to undo raw Bayer colour filter cross-talk before sRGB gamma.
                const int rr = std::clamp((410 * r - 115 * g - 39 * b + 128) >> 8, 0, kLinearMax);
                const int gg = std::clamp((-51 * r + 358 * g - 51 * b + 128) >> 8, 0, kLinearMax);
                const int bb = std::clamp((-26 * r - 102 * g + 384 * b + 128) >> 8, 0, kLinearMax);
                dst[4 * x] = gamma[bb];
                dst[4 * x + 1] = gamma[gg];
                dst[4 * x + 2] = gamma[rr];
                dst[4 * x + 3] = 255;
            }
        }
        const int band_h = y_end - y_start;
        if (libyuv::ARGBToI420(argb_.data() + static_cast<size_t>(y_start) * w * 4, w * 4,
                               out->y() + static_cast<size_t>(y_start) * out->y_stride(),
                               out->y_stride(),
                               out->u() + static_cast<size_t>(y_start / 2) * out->uv_stride(),
                               out->uv_stride(),
                               out->v() + static_cast<size_t>(y_start / 2) * out->uv_stride(),
                               out->uv_stride(), w, band_h) != 0) {
            band_ok[t] = false;
        }
    };

    if (num_threads == 1) {
        run_demosaic_and_i420(0);
    } else {
        std::vector<std::thread> workers;
        workers.reserve(num_threads - 1);
        for (uint32_t t = 1; t < num_threads; ++t) workers.emplace_back(run_demosaic_and_i420, t);
        run_demosaic_and_i420(0);
        for (auto& w_thread : workers) w_thread.join();
    }

    for (bool ok : band_ok) {
        if (!ok) return false;
    }
    return true;
}

void DemosaicBilinear(const uint8_t* mosaic, int width, int height, const BayerFormat& format,
                      uint8_t* argb) {
    for (int y = 0; y < height; ++y) {
        const uint8_t* up = mosaic + static_cast<size_t>(Reflect(y - 1, height)) * width;
        const uint8_t* mid = mosaic + static_cast<size_t>(y) * width;
        const uint8_t* down = mosaic + static_cast<size_t>(Reflect(y + 1, height)) * width;
        uint8_t* out = argb + static_cast<size_t>(y) * width * 4;
        for (int x = 0; x < width; ++x) {
            const int left = Reflect(x - 1, width);
            const int right = Reflect(x + 1, width);
            const int center = mid[x];
            const int horizontal = (mid[left] + mid[right] + 1) >> 1;
            const int vertical = (up[x] + down[x] + 1) >> 1;
            int r, g, b;
            switch (format.ColorAt(x, y)) {
                case BayerColor::kRed:
                    r = center;
                    g = (mid[left] + mid[right] + up[x] + down[x] + 2) >> 2;
                    b = (up[left] + up[right] + down[left] + down[right] + 2) >> 2;
                    break;
                case BayerColor::kBlue:
                    b = center;
                    g = (mid[left] + mid[right] + up[x] + down[x] + 2) >> 2;
                    r = (up[left] + up[right] + down[left] + down[right] + 2) >> 2;
                    break;
                case BayerColor::kGreenRed:
                    // Red to the left and right, blue above and below.
                    g = center;
                    r = horizontal;
                    b = vertical;
                    break;
                case BayerColor::kGreenBlue:
                default:
                    g = center;
                    b = horizontal;
                    r = vertical;
                    break;
            }
            out[4 * x] = static_cast<uint8_t>(b);
            out[4 * x + 1] = static_cast<uint8_t>(g);
            out[4 * x + 2] = static_cast<uint8_t>(r);
            out[4 * x + 3] = 255;
        }
    }
}

}  // namespace aidl::android::hardware::camera::mainline
