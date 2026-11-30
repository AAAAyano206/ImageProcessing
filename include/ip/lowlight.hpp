#pragma once

#include <cstdint>
#include <filesystem>
#include <string>

#include <opencv2/core.hpp>

namespace ip {

enum class NoiseModel { kPoisson, kGaussian };

struct LowlightParams {
  /// 曝光衰减系数：0.1 表示只收到正常曝光的 1/10 光量
  double exposure = 0.1;
  /// 模拟增益（ISO 放大倍数），散粒噪声随它一起放大
  double gain = 8.0;
  /// 读出噪声标准差，单位是 8 位量化级（DN）
  double read_noise = 2.0;
  /// 黑电平偏移，单位是 8 位量化级
  double black_level = 0.0;
  /// JPEG 二次压缩质量，100 表示不压
  int jpeg_quality = 90;
  /// 白平衡增益（B, G, R），用来模拟 AWB 偏差
  double awb[3] = {1.0, 1.0, 1.0};
  /// 随机种子，保证同一参数下结果可复现
  uint64_t seed = 42;
  NoiseModel model = NoiseModel::kPoisson;
};

struct LowlightOutput {
  cv::Mat dark;   ///< 仿真出的暗光图（BGR 8U）
  cv::Mat clean;  ///< 同场景的正常曝光参考（BGR 8U），用于配对评估
};

/// 按物理成像模型生成暗光图：线性化 -> 曝光衰减 -> 散粒/读出噪声 -> 黑电平 -> AWB -> gamma
LowlightOutput simulateLowlight(const cv::Mat& srcBgr, const LowlightParams& params);

/// 输出参数描述（写进 params.json，保证实验可复现）
std::string describeParams(const LowlightParams& params);

/// sRGB 编码值 -> 线性光
void srgbToLinear(const cv::Mat& srgb, cv::Mat& linear);

/// 线性光 -> sRGB 编码值
void linearToSrgb(const cv::Mat& linear, cv::Mat& srgb);

}  // namespace ip
