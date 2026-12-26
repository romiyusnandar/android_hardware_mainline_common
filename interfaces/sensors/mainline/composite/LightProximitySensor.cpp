/*
 * SPDX-FileCopyrightText: The LineageOS Project
 * SPDX-License-Identifier: Apache-2.0
 */

#define LOG_TAG "MainlineSensorsComposite"

#include "LightProximitySensor.h"

#include <android-base/logging.h>
#include <libsensors_common/SensorEvents.h>
#include <libsensors_common/SensorTypes.h>
#include <libsensors_common/Settings.h>

#include <algorithm>
#include <string>

namespace aidl::android::hardware::sensors::mainline {

namespace {

constexpr int64_t kInputPeriodNs = 200LL * 1000 * 1000;  // 5 Hz
constexpr double kDefaultNearLux = 0.5;
constexpr double kDefaultFarLux = 2.0;
// Require consecutive dark samples before entering NEAR to ignore initial
// 0-lux startup readings from ALS hardware on activation.
constexpr int32_t kNearConfirmSamples = 2;

std::string SettingKey(const std::string& name) {
    return std::string(LightProximitySensor::kSettingPrefix) + "." + name;
}

}  // namespace

LightProximitySensor::LightProximitySensor() {
    info_.sensorHandle = -1;
    info_.type = SensorType::PROXIMITY;
    ApplySensorTypeDefaults(&info_);
    info_.name = "Light-based Proximity";
    info_.vendor = "Mainline Sensors HAL";
    info_.version = 1;
    info_.maxRange = 5.0f;
    info_.resolution = 5.0f;
    info_.power = 0.0f;
}

std::vector<SensorType> LightProximitySensor::GetInputSensorTypes() const {
    return {SensorType::LIGHT};
}

int64_t LightProximitySensor::GetInputSamplingPeriodNs() const {
    return kInputPeriodNs;
}

void LightProximitySensor::LoadSettings() {
    Settings& settings = Settings::Get();
    near_lux_ = static_cast<float>(settings.GetDouble(SettingKey("near_lux"), kDefaultNearLux));
    far_lux_ = static_cast<float>(settings.GetDouble(SettingKey("far_lux"), kDefaultFarLux));
    if (far_lux_ < near_lux_) {
        far_lux_ = near_lux_;
    }
    LOG(INFO) << "Light proximity thresholds: near_lux=" << near_lux_ << " far_lux=" << far_lux_;
}

void LightProximitySensor::Activate(bool enabled) {
    active_ = enabled;
    reported_state_ = -1;
    near_samples_ = 0;
    if (enabled) {
        LoadSettings();
    }
    LOG(INFO) << "Light proximity sensor " << (enabled ? "activated" : "deactivated");
}

std::vector<Event> LightProximitySensor::ProcessEvent(const Event& input_event) {
    std::vector<Event> output;
    if (!active_ || input_event.sensorType != SensorType::LIGHT ||
        input_event.payload.getTag() != EventPayload::Tag::scalar) {
        return output;
    }

    const float lux = input_event.payload.get<EventPayload::Tag::scalar>();
    int32_t next_state = reported_state_;
    if (lux <= near_lux_) {
        near_samples_++;
        if (reported_state_ < 0) {
            // Report FAR on initial activation until dark state is confirmed.
            next_state = 0;
        } else if (near_samples_ >= kNearConfirmSamples) {
            next_state = 1;
        }
    } else {
        near_samples_ = 0;
        if (reported_state_ < 0 || lux >= far_lux_) {
            next_state = 0;
        }
    }

    if (next_state != reported_state_) {
        reported_state_ = next_state;
        const float distance = next_state ? 0.0f : info_.maxRange;
        output.push_back(
                MakeScalarEvent(info_.sensorHandle, info_.type, input_event.timestamp, distance));
        LOG(DEBUG) << "Light proximity -> " << (next_state ? "NEAR" : "FAR") << " (lux=" << lux
                   << ")";
    }
    return output;
}

}  // namespace aidl::android::hardware::sensors::mainline
