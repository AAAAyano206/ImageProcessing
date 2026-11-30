#include "ip/resize.hpp"

#include <algorithm>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "ip/common.hpp"

namespace ip {

namespace {

int toCvInterp(Interp interp, bool upscaling) {
  switch (interp) {
    case Interp::kArea:
      // INTER_AREA 只在下采样时正确；放大时退化为双线性，这里显式换成三次插值
      return upscaling ? cv::INTER_CUBIC : cv::INTER_AREA;
    case Interp::kLinear:
      return cv::INTER_LINEAR;
    case Interp::kCubic:
      return cv::INTER_CUBIC;
  }
  return cv::INTER_AREA;
}

std::string interpName(Interp interp) {
  switch (interp) {
    case Interp::kArea: return "area";
    case Interp::kLinear: return "linear";
    case Interp::kCubic: return "cubic";
  }
  return "area";
}

}  // namespace

std::string interpToString(Interp interp) { return interpName(interp); }

Interp parseInterp(const std::string& name) {
  if (name == "area") return Interp::kArea;
  if (name == "linear") return Interp::kLinear;
  if (name == "cubic") return Interp::kCubic;
  throw std::runtime_error("未知插值方式: " + name + "（可选 area/linear/cubic）");
}

SizeMode parseSizeMode(const std::string& name) {
  if (name == "stretch") return SizeMode::kStretch;
  if (name == "short-side") return SizeMode::kShortSide;
  throw std::runtime_error("未知尺寸模式: " + name + "（可选 stretch/short-side）");
}

cv::Size targetSize(cv::Size src, int size, SizeMode mode) {
  if (size <= 0) throw std::runtime_error("目标尺寸必须为正数");
  if (mode == SizeMode::kStretch) return cv::Size(size, size);
  // short-side：短边缩放到 size，长边按比例取整
  const double scale = static_cast<double>(size) / std::min(src.width, src.height);
  return cv::Size(std::max(1, cvRound(src.width * scale)),
                  std::max(1, cvRound(src.height * scale)));
}

std::vector<std::filesystem::path> resizeImage(const cv::Mat& src, const ResizeParams& params,
                                               const std::filesystem::path& outDir,
                                               const std::string& stem,
                                               const std::string& ext) {
  if (src.empty()) throw std::runtime_error("输入图为空");

  std::vector<std::filesystem::path> written;
  for (int size : params.sizes) {
    const cv::Size dst = targetSize(src.size(), size, params.mode);
    if (params.skip_upscale && dst.width > src.cols && dst.height > src.rows) {
      continue;
    }
    const int interp = toCvInterp(params.interp, dst.width * dst.height > src.cols * src.rows);

    cv::Mat resized;
    cv::resize(src, resized, dst, 0, 0, interp);

    const std::string tag = params.mode == SizeMode::kStretch
                                ? std::to_string(size) + "x" + std::to_string(size)
                                : std::to_string(dst.width) + "x" + std::to_string(dst.height);
    const auto outPath = outDir / (stem + "_" + tag + ext);

    std::vector<int> writeParams;
    if (ext == ".jpg" || ext == ".jpeg") {
      writeParams = {cv::IMWRITE_JPEG_QUALITY, params.jpeg_quality};
    } else if (ext == ".png") {
      writeParams = {cv::IMWRITE_PNG_COMPRESSION, 3};
    }
    imwriteChecked(outPath, resized, writeParams);
    written.push_back(outPath);
  }
  return written;
}

}  // namespace ip
