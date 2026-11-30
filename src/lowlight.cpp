#include "ip/lowlight.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <sstream>
#include <stdexcept>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "ip/common.hpp"

namespace ip {

void srgbToLinear(const cv::Mat& srgb, cv::Mat& linear) {
  CV_Assert(srgb.depth() == CV_32F);
  linear.create(srgb.size(), srgb.type());
  const int ch = srgb.channels();
  cv::parallel_for_(cv::Range(0, srgb.rows), [&](const cv::Range& range) {
    for (int y = range.start; y < range.end; ++y) {
      const float* src = srgb.ptr<float>(y);
      float* dst = linear.ptr<float>(y);
      for (int x = 0; x < srgb.cols * ch; ++x) {
        const float c = std::clamp(src[x], 0.0f, 1.0f);
        dst[x] = c <= 0.04045f ? c / 12.92f
                               : std::pow((c + 0.055f) / 1.055f, 2.4f);
      }
    }
  });
}

void linearToSrgb(const cv::Mat& linear, cv::Mat& srgb) {
  CV_Assert(linear.depth() == CV_32F);
  srgb.create(linear.size(), linear.type());
  const int ch = linear.channels();
  cv::parallel_for_(cv::Range(0, linear.rows), [&](const cv::Range& range) {
    for (int y = range.start; y < range.end; ++y) {
      const float* src = linear.ptr<float>(y);
      float* dst = srgb.ptr<float>(y);
      for (int x = 0; x < linear.cols * ch; ++x) {
        const float c = std::clamp(src[x], 0.0f, 1.0f);
        dst[x] = c <= 0.0031308f ? c * 12.92f
                                 : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
      }
    }
  });
}

LowlightOutput simulateLowlight(const cv::Mat& srcBgr, const LowlightParams& params) {
  if (params.exposure <= 0.0 || params.gain <= 0.0) {
    throw std::runtime_error("exposure 与 gain 必须为正数");
  }

  // 统一成三通道 BGR：灰度复制三份，BGRA 拆掉 alpha（透明度与成像噪声无关）
  cv::Mat bgr;
  if (srcBgr.channels() == 3) {
    bgr = srcBgr;
  } else if (srcBgr.channels() == 4) {
    cv::cvtColor(srcBgr, bgr, cv::COLOR_BGRA2BGR);
  } else if (srcBgr.channels() == 1) {
    cv::cvtColor(srcBgr, bgr, cv::COLOR_GRAY2BGR);
  } else {
    throw std::runtime_error("不支持的通道数: " + std::to_string(srcBgr.channels()));
  }

  // 1. sRGB 编码值 -> 线性光
  cv::Mat linear;
  srgbToLinear(toFloat01(bgr), linear);

  // 2. 曝光衰减：只拿到正常曝光 exposure 比例的光子
  cv::Mat scene = linear * params.exposure;

  // 3. 传感器噪声。异方差高斯模型：Var(I) = k_shot * gain * I + read^2
  //    散粒噪声与信号同增，读噪声是常数底噪 —— 这是暗部信噪比差的根本原因。
  cv::Mat noisy = scene.clone();
  const double read_sigma = params.read_noise / 255.0;
  const double k_shot = 0.02;

  std::mt19937_64 rng(params.seed);
  std::normal_distribution<double> gauss(0.0, 1.0);
  std::poisson_distribution<long long> poisson(1.0);

  const int ch = noisy.channels();
  for (int y = 0; y < noisy.rows; ++y) {
    float* row = noisy.ptr<float>(y);
    for (int x = 0; x < noisy.cols * ch; ++x) {
      const double signal = std::clamp<double>(row[x], 0.0, 1.0);
      const double variance = k_shot * params.gain * signal + read_sigma * read_sigma;
      double sample = signal;
      if (params.model == NoiseModel::kPoisson) {
        // 泊松采样：以 signal * 1e4 为期望电子数，再缩回 [0,1]
        constexpr double kScale = 1e4;
        poisson.param(std::poisson_distribution<long long>::param_type(signal * kScale));
        sample = static_cast<double>(poisson(rng)) / kScale;
      }
      sample += std::sqrt(variance) * gauss(rng);
      row[x] = static_cast<float>(sample);
    }
  }

  // 4. 黑电平偏移（模拟传感器暗电流底噪在阴影处抬起的灰雾）
  if (params.black_level != 0.0) {
    noisy += params.black_level / 255.0;
  }

  // 5. 白平衡增益（B, G, R）
  const int channel_order[3] = {0, 1, 2};  // BGR
  for (int c = 0; c < 3 && c < ch; ++c) {
    cv::Mat plane(noisy.rows, noisy.cols, CV_32F);
    cv::extractChannel(noisy, plane, channel_order[c]);
    plane *= params.awb[c];
    cv::insertChannel(plane, noisy, channel_order[c]);
  }

  // 6. 回到 sRGB 编码域并量化到 8 位，模拟相机内 tone curve
  cv::Mat srgb;
  linearToSrgb(noisy, srgb);
  cv::Mat dark8 = to8U(srgb);

  if (params.jpeg_quality < 100) {
    std::vector<uchar> buffer;
    const std::vector<int> jpegParams = {cv::IMWRITE_JPEG_QUALITY, params.jpeg_quality};
    if (!cv::imencode(".jpg", dark8, buffer, jpegParams)) {
      throw std::runtime_error("JPEG 编码失败");
    }
    dark8 = cv::imdecode(buffer, cv::IMREAD_COLOR);
  }

  LowlightOutput out;
  out.dark = dark8;
  out.clean = bgr.clone();
  return out;
}

std::string describeParams(const LowlightParams& p) {
  std::ostringstream os;
  os << "{\n"
     << "  \"exposure\": " << p.exposure << ",\n"
     << "  \"gain\": " << p.gain << ",\n"
     << "  \"read_noise_dn\": " << p.read_noise << ",\n"
     << "  \"black_level_dn\": " << p.black_level << ",\n"
     << "  \"jpeg_quality\": " << p.jpeg_quality << ",\n"
     << "  \"awb\": [" << p.awb[0] << ", " << p.awb[1] << ", " << p.awb[2] << "],\n"
     << "  \"noise_model\": \"" << (p.model == NoiseModel::kPoisson ? "poisson" : "gaussian")
     << "\",\n"
     << "  \"seed\": " << p.seed << "\n"
     << "}\n";
  return os.str();
}

}  // namespace ip
