#include "ip/evaluate.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

#include "ip/common.hpp"

namespace ip {

namespace {

/// 统一成单通道 32F，值域 [0,255]，避免 8U/16U/彩色不同口径混算
cv::Mat toGray32F(const cv::Mat& image) {
  cv::Mat gray;
  if (image.channels() == 3) {
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
  } else if (image.channels() == 4) {
    cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
  } else if (image.channels() == 1) {
    gray = image;
  } else {
    throw std::runtime_error("不支持的通道数: " + std::to_string(image.channels()));
  }
  cv::Mat out;
  if (gray.depth() == CV_8U) {
    gray.convertTo(out, CV_32F);
  } else if (gray.depth() == CV_16U) {
    gray.convertTo(out, CV_32F, 1.0 / 257.0);  // 归一化到 8 位量化级
  } else {
    gray.convertTo(out, CV_32F);
  }
  return out;
}

double ssimMapMean(const cv::Mat& a, const cv::Mat& b, const EvalParams& params) {
  // 标准差与协方差必须各自用「自身」的均值计算（旧实现混用了均值，并且对协方差取了 abs）
  constexpr double kC1 = (0.01 * 255.0) * (0.01 * 255.0);
  constexpr double kC2 = (0.03 * 255.0) * (0.03 * 255.0);

  const cv::Size ksize(params.window, params.window);
  const double sigma = params.gaussian_sigma;

  cv::Mat mu1, mu2, mu1_sq, mu2_sq, mu1_mu2;
  cv::Mat sigma1_sq, sigma2_sq, sigma12;

  cv::GaussianBlur(a, mu1, ksize, sigma);
  cv::GaussianBlur(b, mu2, ksize, sigma);
  cv::multiply(mu1, mu1, mu1_sq);
  cv::multiply(mu2, mu2, mu2_sq);
  cv::multiply(mu1, mu2, mu1_mu2);

  cv::Mat a_sq, b_sq, ab;
  cv::multiply(a, a, a_sq);
  cv::multiply(b, b, b_sq);
  cv::multiply(a, b, ab);

  cv::Mat ea, eb, eab;
  cv::GaussianBlur(a_sq, ea, ksize, sigma);
  cv::GaussianBlur(b_sq, eb, ksize, sigma);
  cv::GaussianBlur(ab, eab, ksize, sigma);

  sigma1_sq = ea - mu1_sq;
  sigma2_sq = eb - mu2_sq;
  sigma12 = eab - mu1_mu2;  // 保留符号：协方差为负时 SSIM 必须下降

  // MatExpr 没有 mul()，先落成 Mat 再逐元素相乘
  cv::Mat num_l = 2.0 * mu1_mu2 + kC1;
  cv::Mat num_r = 2.0 * sigma12 + kC2;
  cv::Mat den_l = mu1_sq + mu2_sq + kC1;
  cv::Mat den_r = sigma1_sq + sigma2_sq + kC2;
  cv::Mat numerator = num_l.mul(num_r);
  cv::Mat denominator = den_l.mul(den_r);

  cv::Mat ssimMap;
  cv::divide(numerator, denominator, ssimMap);

  // 边界受 GaussianBlur 反射填充影响，裁剪若干像素后再平均
  const int border = std::min({params.window / 2, ssimMap.rows / 2, ssimMap.cols / 2});
  cv::Mat core = ssimMap(cv::Rect(border, border,
                                  ssimMap.cols - 2 * border, ssimMap.rows - 2 * border));
  return cv::mean(core)[0];
}

double ssimGlobal(const cv::Mat& a, const cv::Mat& b) {
  constexpr double kC1 = (0.01 * 255.0) * (0.01 * 255.0);
  constexpr double kC2 = (0.03 * 255.0) * (0.03 * 255.0);
  const double mu1 = cv::mean(a)[0];
  const double mu2 = cv::mean(b)[0];

  cv::Mat a_c = a.clone();
  cv::Mat b_c = b.clone();
  a_c -= mu1;
  b_c -= mu2;
  cv::Mat ac2 = a_c.mul(a_c);
  cv::Mat bc2 = b_c.mul(b_c);
  cv::Mat abc = a_c.mul(b_c);
  const double var1 = cv::mean(ac2)[0];
  const double var2 = cv::mean(bc2)[0];
  const double cov = cv::mean(abc)[0];

  return ((2.0 * mu1 * mu2 + kC1) * (2.0 * cov + kC2)) /
         ((mu1 * mu1 + mu2 * mu2 + kC1) * (var1 + var2 + kC2));
}

}  // namespace

Metrics evaluatePair(const cv::Mat& ref, const cv::Mat& test, const EvalParams& params) {
  if (ref.empty() || test.empty()) throw std::runtime_error("评估输入为空");
  if (ref.size() != test.size()) {
    throw std::runtime_error("尺寸不一致: ref " + std::to_string(ref.cols) + "x" +
                             std::to_string(ref.rows) + " vs test " +
                             std::to_string(test.cols) + "x" +
                             std::to_string(test.rows));
  }

  const cv::Mat a = toGray32F(ref);
  const cv::Mat b = toGray32F(test);

  cv::Mat diff;
  cv::absdiff(a, b, diff);
  diff = diff.mul(diff);
  const double mse = cv::mean(diff)[0];

  Metrics m;
  m.mse = mse;
  if (mse <= 0.0) {
    m.identical = true;
    m.psnr = params.psnr_cap;
    m.ssim = 1.0;
    return m;
  }

  // PSNR：10 * log10(MAX^2 / MSE)，MAX = 255（8 位量化级）
  m.psnr = 10.0 * std::log10((255.0 * 255.0) / mse);
  m.ssim = params.windowed_ssim ? ssimMapMean(a, b, params) : ssimGlobal(a, b);
  return m;
}

EvalSummary summarize(const std::vector<EvalRow>& rows) {
  EvalSummary s;
  if (rows.empty()) return s;

  s.count = rows.size();
  std::vector<double> psnrs, ssims;
  psnrs.reserve(rows.size());
  ssims.reserve(rows.size());

  double minPsnr = std::numeric_limits<double>::max();
  double minSsim = std::numeric_limits<double>::max();
  for (const auto& row : rows) {
    psnrs.push_back(row.metrics.psnr);
    ssims.push_back(row.metrics.ssim);
    if (row.metrics.psnr < minPsnr) {
      minPsnr = row.metrics.psnr;
      s.worst_name = row.name;
    }
    minSsim = std::min(minSsim, row.metrics.ssim);
  }

  const auto mean = [](const std::vector<double>& v) {
    return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
  };
  const auto stdev = [&mean](const std::vector<double>& v) {
    const double mu = mean(v);
    double acc = 0.0;
    for (double x : v) acc += (x - mu) * (x - mu);
    return std::sqrt(acc / static_cast<double>(v.size()));
  };

  s.mean_psnr = mean(psnrs);
  s.mean_ssim = mean(ssims);
  s.std_psnr = stdev(psnrs);
  s.std_ssim = stdev(ssims);
  s.min_psnr = minPsnr;
  s.min_ssim = minSsim;
  return s;
}

void writeCsv(const std::filesystem::path& path, const std::vector<EvalRow>& rows,
              const EvalSummary& summary) {
  ensureDirectory(path.parent_path());
  std::ofstream out(path.string());
  if (!out) throw std::runtime_error("无法写入 CSV: " + path.string());

  out << "name,psnr_db,ssim,mse\n";
  for (const auto& row : rows) {
    out << row.name << ',' << row.metrics.psnr << ',' << row.metrics.ssim << ','
        << row.metrics.mse << '\n';
  }
  out << "#summary,mean_psnr=" << summary.mean_psnr << ",std_psnr=" << summary.std_psnr
      << ",mean_ssim=" << summary.mean_ssim << ",std_ssim=" << summary.std_ssim
      << ",min_psnr=" << summary.min_psnr << ",min_ssim=" << summary.min_ssim
      << ",worst=" << summary.worst_name << '\n';
}

}  // namespace ip
