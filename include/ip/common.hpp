#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace ip {

namespace fs = std::filesystem;

/// 输入/输出配对：源文件与目标文件
struct FileTask {
  fs::path in;
  fs::path out;
};

/// 递归枚举输入目录下的图片，按相对路径映射到输出目录（保持目录结构）
/// @param exts 允许的扩展名（小写，含点），空表示使用默认集合
std::vector<FileTask> enumerateImages(const fs::path& inDir, const fs::path& outDir,
                                      bool recursive,
                                      const std::vector<std::string>& exts = {});

/// 读取图片：保留原始位深与 alpha 通道
cv::Mat imreadAny(const fs::path& path);

/// 写盘并检查结果，失败时抛出带路径的异常（不再静默失败）
void imwriteChecked(const fs::path& path, const cv::Mat& image,
                    const std::vector<int>& params = {});

/// 确保目录存在
void ensureDirectory(const fs::path& dir);

/// 解析 "256,512" 这类尺寸列表
std::vector<int> parseIntList(const std::string& text);

/// 解析 "0.1,0.2" 这类浮点列表
std::vector<double> parseDoubleList(const std::string& text);

/// 把 8U/16U/32F 图统一成 CV_32F，值域归一化到 [0,1]
cv::Mat toFloat01(const cv::Mat& image);

/// CV_32F [0,1] 转回 8 位
cv::Mat to8U(const cv::Mat& image);

}  // namespace ip
