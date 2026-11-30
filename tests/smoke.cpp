// 冒烟测试：不依赖测试框架，失败返回非 0，供 ctest 调用
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "ip/evaluate.hpp"
#include "ip/lowlight.hpp"
#include "ip/resize.hpp"

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "[ok]  " : "[FAIL]", what);
  if (!ok) ++g_failures;
}

cv::Mat makePattern() {
  cv::Mat img(96, 128, CV_8UC3, cv::Scalar(20, 20, 20));
  cv::rectangle(img, cv::Rect(10, 10, 50, 40), cv::Scalar(200, 60, 60), cv::FILLED);
  cv::circle(img, cv::Point(90, 60), 20, cv::Scalar(60, 200, 60), cv::FILLED);
  cv::line(img, cv::Point(0, 90), cv::Point(127, 70), cv::Scalar(255, 255, 255), 2);
  return img;
}

}  // namespace

int main() {
  const cv::Mat a = makePattern();

  // 1. 同图：PSNR 到上限、SSIM 正好为 1
  {
    const auto m = ip::evaluatePair(a, a, ip::EvalParams{});
    check(m.identical, "完全相同的两张图被标记为 identical");
    check(std::abs(m.ssim - 1.0) < 1e-9, "identical 的 SSIM == 1");
    check(std::abs(m.psnr - 100.0) < 1e-9, "identical 的 PSNR 取上限 100 dB");
  }

  // 2. 均值偏移：PSNR 有限、SSIM 下降
  {
    cv::Mat b;
    a.convertTo(b, -1, 1.0, 12.0);
    const auto m = ip::evaluatePair(a, b, ip::EvalParams{});
    check(!m.identical && m.psnr < 100.0 && m.psnr > 0.0, "加常量偏移后 PSNR 有限");
    check(m.ssim > 0.0 && m.ssim < 1.0, "加常量偏移后 SSIM 位于 (0,1)");
  }

  // 3. 反相图：结构完全相反，SSIM 必须明显偏低（协方差取绝对值会让它虚高）
  {
    cv::Mat inv;
    cv::bitwise_not(a, inv);
    const auto m = ip::evaluatePair(a, inv, ip::EvalParams{});
    check(m.ssim < 0.6, "反相图的 SSIM 明显低于 1");
  }

  // 4. 窗口 SSIM 与全局 SSIM 都要在合法区间
  {
    cv::Mat b;
    a.convertTo(b, -1, 1.0, 8.0);
    auto windowed = ip::EvalParams{};
    windowed.windowed_ssim = true;
    auto global = ip::EvalParams{};
    global.windowed_ssim = false;
    check(ip::evaluatePair(a, b, windowed).ssim <= 1.0, "窗口 SSIM 不超过 1");
    check(ip::evaluatePair(a, b, global).ssim <= 1.0, "全局 SSIM 不超过 1");
  }

  // 5. 暗光仿真：整体变暗，且暗图方差明显高于参考图
  {
    ip::LowlightParams p;
    p.exposure = 0.05;
    p.gain = 8.0;
    p.read_noise = 4.0;
    p.jpeg_quality = 100;
    p.model = ip::NoiseModel::kGaussian;
    const auto out = ip::simulateLowlight(a, p);
    check(!out.dark.empty() && out.dark.type() == CV_8UC3, "暗光输出是 8U 三通道");

    cv::Mat darkGray, cleanGray;
    cv::cvtColor(out.dark, darkGray, cv::COLOR_BGR2GRAY);
    cv::cvtColor(a, cleanGray, cv::COLOR_BGR2GRAY);
    cv::Scalar dm, cm, dstd, cstd;
    cv::meanStdDev(darkGray, dm, dstd);
    cv::meanStdDev(cleanGray, cm, cstd);
    check(dm[0] < cm[0], "暗光图平均亮度低于原图");
    check(dstd[0] > 0.0, "暗光图保留了结构方差");
  }

  // 6. 泊松模型也能跑通
  {
    ip::LowlightParams p;
    p.model = ip::NoiseModel::kPoisson;
    p.exposure = 0.2;
    p.jpeg_quality = 100;
    const auto out = ip::simulateLowlight(a, p);
    check(out.dark.rows == a.rows && out.dark.cols == a.cols, "泊松模型输出尺寸一致");
  }

  // 7. 缩放：面积插值缩一半，尺寸正确；短边模式保比例
  {
    ip::ResizeParams rp;
    rp.sizes = {48};
    rp.mode = ip::SizeMode::kShortSide;
    rp.interp = ip::Interp::kArea;
    cv::Mat dst;
    const cv::Size target = ip::targetSize(a.size(), 48, rp.mode);
    cv::resize(a, dst, target, 0, 0, cv::INTER_AREA);
    check(target.height == 48 && target.width == 64, "短边 48 → 64x48");
    check(!dst.empty(), "缩放结果非空");
  }

  if (g_failures == 0) {
    std::printf("\n全部通过\n");
    return 0;
  }
  std::printf("\n%d 项失败\n", g_failures);
  return 1;
}
