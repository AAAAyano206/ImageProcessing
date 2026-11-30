#include "ip/common.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <set>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>

namespace ip {

namespace {

const std::set<std::string> kDefaultExts = {
    ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"};

std::string lowerExt(const fs::path& p) {
  std::string ext = p.extension().string();
  std::transform(ext.begin(), ext.end(), ext.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return ext;
}

}  // namespace

std::vector<FileTask> enumerateImages(const fs::path& inDir, const fs::path& outDir,
                                      bool recursive,
                                      const std::vector<std::string>& exts) {
  if (!fs::exists(inDir) || !fs::is_directory(inDir)) {
    throw std::runtime_error("输入目录不存在: " + inDir.string());
  }

  std::set<std::string> allowed;
  if (exts.empty()) {
    allowed = kDefaultExts;
  } else {
    allowed.insert(exts.begin(), exts.end());
  }

  std::vector<fs::path> files;
  if (recursive) {
    for (auto it = fs::recursive_directory_iterator(inDir);
         it != fs::recursive_directory_iterator(); ++it) {
      if (it->is_regular_file() && allowed.count(lowerExt(it->path()))) {
        files.push_back(it->path());
      }
    }
  } else {
    for (auto it = fs::directory_iterator(inDir); it != fs::directory_iterator(); ++it) {
      if (it->is_regular_file() && allowed.count(lowerExt(it->path()))) {
        files.push_back(it->path());
      }
    }
  }

  std::sort(files.begin(), files.end());

  std::vector<FileTask> tasks;
  tasks.reserve(files.size());
  for (const auto& f : files) {
    const auto rel = fs::relative(f, inDir);
    tasks.push_back(FileTask{f, outDir / rel});
  }
  return tasks;
}

cv::Mat imreadAny(const fs::path& path) {
  // IMREAD_UNCHANGED：保留 16 位位深、alpha 通道与灰度单通道，避免隐式降位
  cv::Mat image = cv::imread(path.string(), cv::IMREAD_UNCHANGED);
  if (image.empty()) {
    throw std::runtime_error("无法读取图片: " + path.string());
  }
  return image;
}

void imwriteChecked(const fs::path& path, const cv::Mat& image,
                    const std::vector<int>& params) {
  ensureDirectory(path.parent_path());
  if (!cv::imwrite(path.string(), image, params)) {
    throw std::runtime_error("写入失败（检查目录权限与扩展名）: " + path.string());
  }
}

void ensureDirectory(const fs::path& dir) {
  if (dir.empty()) return;
  std::error_code ec;
  fs::create_directories(dir, ec);
  if (ec) {
    throw std::runtime_error("无法创建目录 " + dir.string() + ": " + ec.message());
  }
}

std::vector<int> parseIntList(const std::string& text) {
  std::vector<int> values;
  std::string token;
  for (char c : text + ",") {
    if (c == ',' || c == ' ') {
      if (!token.empty()) {
        values.push_back(std::stoi(token));
        token.clear();
      }
    } else {
      token.push_back(c);
    }
  }
  return values;
}

std::vector<double> parseDoubleList(const std::string& text) {
  std::vector<double> values;
  std::string token;
  for (char c : text + ",") {
    if (c == ',' || c == ' ') {
      if (!token.empty()) {
        values.push_back(std::stod(token));
        token.clear();
      }
    } else {
      token.push_back(c);
    }
  }
  return values;
}

cv::Mat toFloat01(const cv::Mat& image) {
  cv::Mat out;
  if (image.depth() == CV_32F) {
    out = image.clone();
  } else if (image.depth() == CV_16U) {
    image.convertTo(out, CV_32F, 1.0 / 65535.0);
  } else if (image.depth() == CV_8U) {
    image.convertTo(out, CV_32F, 1.0 / 255.0);
  } else {
    throw std::runtime_error("不支持的位深（仅支持 8U/16U/32F）");
  }
  return out;
}

cv::Mat to8U(const cv::Mat& image) {
  // 用 setTo + 掩码裁剪，避免依赖 cv::max/min 的标量重载（对 MatExpr 不友好）
  cv::Mat clipped = image.clone();
  clipped.setTo(0.0, clipped < 0.0);
  clipped.setTo(1.0, clipped > 1.0);
  cv::Mat out;
  clipped.convertTo(out, CV_8U, 255.0);
  return out;
}

}  // namespace ip
