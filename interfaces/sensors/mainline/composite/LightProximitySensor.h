/*
 * SPDX-FileCopyrightText: The LineageOS Project
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>

#include "CompositeSensor.h"

namespace aidl::android::hardware::sensors::mainline {

/*
 * Virtual PROXIMITY sensor derived from the ambient LIGHT sensor for devices
 * without a dedicated hardware proximity sensor (e.g. ultrasonic-only phones).
 *
 * Reports 0.0 cm (near) when illuminance drops to or below near_lux, and
 * 5.0 cm (far) when illuminance rises to or above far_lux (hysteresis).
 *
 * Disabled by default; enable with "composite.light_proximity.enabled".
 * Thresholds are re-read on every activation:
 *   composite.light_proximity.near_lux (default: 2.0)
 *   composite.light_proximity.far_lux  (default: 5.0)
 */
class LightProximitySensor : public CompositeSensorBase {
  public:
    static constexpr const char* kSettingPrefix = "composite.light_proximity";

    LightProximitySensor();

    std::vector<SensorType> GetInputSensorTypes() const override;
    int64_t GetInputSamplingPeriodNs() const override;
    void Activate(bool enabled) override;
    std::vector<Event> ProcessEvent(const Event& input_event) override;

  private:
    void LoadSettings();

    float near_lux_ = 0.5f;
    float far_lux_ = 2.0f;
    int32_t reported_state_ = -1;  // -1 unknown, 0 far, 1 near
    int32_t near_samples_ = 0;
};

}  // namespace aidl::android::hardware::sensors::mainline
