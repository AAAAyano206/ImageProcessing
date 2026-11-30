#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace ip {

enum class Interp { kArea, kLinear, kCubic };
enum class SizeMode { kStretch, kShortSide };

struct ResizeParams {
  std::vector<int> sizes = {256, 512};
  Interp interp = Interp::kArea;
  SizeMode mode = SizeMode::kStretch;
  bool recursive = true;
  int jpeg_quality = 95;
  bool skip_upscale = false;
};

/// 对单张图生成所有目标尺寸，返回实际写出的文件列表
std::vector<std::filesystem::path> resizeImage(const cv::Mat& src, const ResizeParams& params,
                                               const std::filesystem::path& outDir,
                                               const std::string& stem,
                                               const std::string& ext);

/// 插值名称 <-> 枚举
Interp parseInterp(const std::string& name);
SizeMode parseSizeMode(const std::string& name);

/// 插值名（用于日志）
std::string interpToString(Interp interp);

/// 按模式计算目标尺寸
cv::Size targetSize(cv::Size src, int size, SizeMode mode);

}  // namespace ip
