#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace ip {

struct EvalParams {
  /// true：用高斯窗计算局部 SSIM 再平均（贴近 scikit-image 默认口径）
  bool windowed_ssim = true;
  int window = 7;
  double gaussian_sigma = 1.5;
  /// 是否把无限大的 PSNR（两图完全一致）报告为 100 dB
  double psnr_cap = 100.0;
};

struct Metrics {
  double mse = 0.0;
  double psnr = 0.0;
  double ssim = 0.0;
  bool identical = false;
};

/// 计算两张图的 MSE / PSNR / SSIM。转灰度后计算（8U 量化级，L=255）
Metrics evaluatePair(const cv::Mat& ref, const cv::Mat& test, const EvalParams& params);

/// 结果行，用于逐文件报告与 CSV
struct EvalRow {
  std::string name;
  Metrics metrics;
};

struct EvalSummary {
  size_t count = 0;
  double mean_psnr = 0.0;
  double mean_ssim = 0.0;
  double std_psnr = 0.0;
  double std_ssim = 0.0;
  double min_psnr = 0.0;
  double min_ssim = 0.0;
  std::string worst_name;
};

EvalSummary summarize(const std::vector<EvalRow>& rows);

/// 写 CSV（name,psnr,ssim,mse）并追加汇总行
void writeCsv(const std::filesystem::path& path, const std::vector<EvalRow>& rows,
              const EvalSummary& summary);

}  // namespace ip
