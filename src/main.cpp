// 统一 CLI 入口：ip lowlight / ip resize / ip evaluate
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "ip/common.hpp"
#include "ip/evaluate.hpp"
#include "ip/lowlight.hpp"
#include "ip/resize.hpp"

namespace {

namespace fs = std::filesystem;

using Args = std::map<std::string, std::string>;

Args parseArgs(int argc, char** argv, int from) {
  Args args;
  for (int i = from; i < argc; ++i) {
    const std::string key(argv[i]);
    if (key.rfind("--", 0) != 0) {
      throw std::runtime_error("无法识别的参数: " + key);
    }
    if (i + 1 >= argc || std::string(argv[i + 1]).rfind("--", 0) == 0) {
      args[key.substr(2)] = "1";  // 布尔开关
    } else {
      args[key.substr(2)] = argv[++i];
    }
  }
  return args;
}

std::string require(const Args& args, const std::string& key) {
  auto it = args.find(key);
  if (it == args.end() || it->second.empty()) {
    throw std::runtime_error("缺少参数 --" + key);
  }
  return it->second;
}

std::string opt(const Args& args, const std::string& key, const std::string& fallback) {
  auto it = args.find(key);
  return it == args.end() ? fallback : it->second;
}

double optDouble(const Args& args, const std::string& key, double fallback) {
  auto it = args.find(key);
  return it == args.end() ? fallback : std::stod(it->second);
}

int optInt(const Args& args, const std::string& key, int fallback) {
  auto it = args.find(key);
  return it == args.end() ? fallback : std::stoi(it->second);
}

bool isFlag(const Args& args, const std::string& key) {
  auto it = args.find(key);
  if (it == args.end()) return false;
  return it->second == "1" || it->second == "true" || it->second == "yes";
}

void printUsage() {
  std::cout
      << "用法:\n"
      << "  ip lowlight --in <图片或目录> --out <目录> [--exposure 0.1] [--gain 8]\n"
      << "             [--read-noise 2] [--black-level 0] [--jpeg 90]\n"
      << "             [--awb 1,1,1] [--seed 42] [--noise poisson|gaussian]\n"
      << "     输出 <out>/lowlight/*.jpg、<out>/reference/*.png、<out>/params.json\n\n"
      << "  ip resize --in <目录> --out <目录> [--sizes 256,512]\n"
      << "            [--interp area|linear|cubic] [--mode stretch|short-side]\n"
      << "            [--jpeg 95] [--no-upscale]\n\n"
      << "  ip evaluate --ref <目录> --test <目录> [--csv <文件>]\n"
      << "              [--window 7] [--sigma 1.5] [--global-ssim]\n\n"
      << "通用：--recursive 0 关闭递归（默认递归）\n";
}

int runLowlight(const Args& args) {
  const fs::path in = require(args, "in");
  const fs::path out = require(args, "out");

  ip::LowlightParams params;
  params.exposure = optDouble(args, "exposure", params.exposure);
  params.gain = optDouble(args, "gain", params.gain);
  params.read_noise = optDouble(args, "read-noise", params.read_noise);
  params.black_level = optDouble(args, "black-level", params.black_level);
  params.jpeg_quality = optInt(args, "jpeg", params.jpeg_quality);
  params.seed = static_cast<uint64_t>(std::stoll(opt(args, "seed", "42")));
  const std::string noise = opt(args, "noise", "poisson");
  if (noise == "poisson") {
    params.model = ip::NoiseModel::kPoisson;
  } else if (noise == "gaussian") {
    params.model = ip::NoiseModel::kGaussian;
  } else {
    throw std::runtime_error("--noise 只支持 poisson 或 gaussian");
  }
  const auto awb = ip::parseDoubleList(opt(args, "awb", "1,1,1"));
  if (awb.size() != 3) throw std::runtime_error("--awb 需要 3 个逗号分隔的数值");
  for (int i = 0; i < 3; ++i) params.awb[i] = awb[i];

  const bool recursive = !isFlag(args, "no-recursive") && opt(args, "recursive", "1") != "0";
  const auto tasks = ip::enumerateImages(in, out, recursive, {".png", ".jpg", ".jpeg", ".bmp"});
  if (tasks.empty()) throw std::runtime_error("输入目录里没有找到图片: " + in.string());

  std::atomic<size_t> done{0};
  std::mutex ioMutex;
  cv::parallel_for_(cv::Range(0, static_cast<int>(tasks.size())), [&](const cv::Range& range) {
    for (int i = range.start; i < range.end; ++i) {
      const auto& task = tasks[static_cast<size_t>(i)];
      const cv::Mat src = ip::imreadAny(task.in);

      auto local = params;
      // 每张图独立扰动种子，避免整批图出现完全相同的噪声模式
      local.seed = params.seed + static_cast<uint64_t>(i) * 7919u;

      const auto result = ip::simulateLowlight(src, local);
      const auto rel = fs::relative(task.in, in);
      const auto darkPath = out / "lowlight" / rel;
      const auto cleanPath = out / "reference" / rel.parent_path() / (rel.stem().string() + ".png");

      // 编码参数按扩展名选，避免把 JPEG 参数传给 PNG 编码器
      std::vector<int> darkParams;
      const std::string ext = rel.extension().string();
      if (ext == ".jpg" || ext == ".jpeg") {
        darkParams = {cv::IMWRITE_JPEG_QUALITY, params.jpeg_quality};
      } else if (ext == ".png") {
        darkParams = {cv::IMWRITE_PNG_COMPRESSION, 3};
      }
      ip::imwriteChecked(darkPath, result.dark, darkParams);
      ip::imwriteChecked(cleanPath, result.clean, {cv::IMWRITE_PNG_COMPRESSION, 3});

      const size_t n = ++done;
      std::lock_guard<std::mutex> lock(ioMutex);
      std::cout << "[" << n << "/" << tasks.size() << "] " << rel.string() << " -> "
                << fs::relative(darkPath, out).string() << std::endl;
    }
  });

  std::ofstream paramsFile(out / "params.json");
  if (!paramsFile) throw std::runtime_error("无法写入 params.json");
  paramsFile << ip::describeParams(params);
  std::cout << "完成 " << tasks.size() << " 张，参数见 " << (out / "params.json").string()
            << std::endl;
  return 0;
}

int runResize(const Args& args) {
  const fs::path in = require(args, "in");
  const fs::path out = require(args, "out");

  ip::ResizeParams params;
  params.sizes = ip::parseIntList(opt(args, "sizes", "256,512"));
  params.interp = ip::parseInterp(opt(args, "interp", "area"));
  params.mode = ip::parseSizeMode(opt(args, "mode", "stretch"));
  params.jpeg_quality = optInt(args, "jpeg", 95);
  params.skip_upscale = isFlag(args, "no-upscale");

  const bool recursive = !isFlag(args, "no-recursive") && opt(args, "recursive", "1") != "0";
  const auto tasks = ip::enumerateImages(in, out, recursive);
  if (tasks.empty()) throw std::runtime_error("输入目录里没有找到图片: " + in.string());

  std::atomic<size_t> done{0};
  std::mutex ioMutex;
  cv::parallel_for_(cv::Range(0, static_cast<int>(tasks.size())), [&](const cv::Range& range) {
    for (int i = range.start; i < range.end; ++i) {
      const auto& task = tasks[static_cast<size_t>(i)];
      const cv::Mat src = ip::imreadAny(task.in);
      ip::ensureDirectory(task.out.parent_path());

      const std::string ext = task.in.extension().string();
      const std::string stem = task.in.stem().string();
      const auto written =
          ip::resizeImage(src, params, task.out.parent_path(), stem, ext);

      const size_t n = ++done;
      std::lock_guard<std::mutex> lock(ioMutex);
      std::cout << "[" << n << "/" << tasks.size() << "] " << task.in.filename().string()
                << " -> " << written.size() << " 张 (" << ip::interpToString(params.interp)
                << ")" << std::endl;
    }
  });

  std::cout << "完成 " << tasks.size() << " 张输入" << std::endl;
  return 0;
}

int runEvaluate(const Args& args) {
  const fs::path refDir = require(args, "ref");
  const fs::path testDir = require(args, "test");

  ip::EvalParams params;
  params.window = optInt(args, "window", 7);
  params.gaussian_sigma = optDouble(args, "sigma", 1.5);
  params.windowed_ssim = !isFlag(args, "global-ssim");

  // 以参考目录为基准逐个比对，测试图按相同相对路径查找
  const auto refTasks = ip::enumerateImages(refDir, refDir, true);
  if (refTasks.empty()) throw std::runtime_error("参考目录里没有图片: " + refDir.string());

  std::vector<ip::EvalRow> rows;
  rows.reserve(refTasks.size());
  std::mutex rowsMutex;

  cv::parallel_for_(cv::Range(0, static_cast<int>(refTasks.size())), [&](const cv::Range& range) {
    for (int i = range.start; i < range.end; ++i) {
      const auto rel = fs::relative(refTasks[static_cast<size_t>(i)].in, refDir);
      const fs::path testPath = testDir / rel;
      const cv::Mat ref = ip::imreadAny(refDir / rel);
      const cv::Mat test = ip::imreadAny(testPath);

      ip::EvalRow row;
      row.name = rel.string();
      row.metrics = ip::evaluatePair(ref, test, params);
      std::lock_guard<std::mutex> lock(rowsMutex);
      rows.push_back(std::move(row));
    }
  });

  std::sort(rows.begin(), rows.end(),
            [](const ip::EvalRow& a, const ip::EvalRow& b) { return a.name < b.name; });
  const auto summary = ip::summarize(rows);

  for (const auto& row : rows) {
    std::printf("%-40s PSNR %6.2f dB  SSIM %.4f\n", row.name.c_str(), row.metrics.psnr,
                row.metrics.ssim);
  }
  std::printf("\n%d 张 | mean PSNR %.2f dB (±%.2f) | mean SSIM %.4f (±%.4f) | 最差 %s\n",
              static_cast<int>(summary.count), summary.mean_psnr, summary.std_psnr,
              summary.mean_ssim, summary.std_ssim, summary.worst_name.c_str());

  if (args.count("csv")) {
    ip::writeCsv(opt(args, "csv", "report.csv"), rows, summary);
    std::cout << "CSV 已写入 " << opt(args, "csv", "report.csv") << std::endl;
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2) {
      printUsage();
      return 1;
    }
    const std::string cmd(argv[1]);
    const Args args = parseArgs(argc, argv, 2);

    if (cmd == "lowlight") return runLowlight(args);
    if (cmd == "resize") return runResize(args);
    if (cmd == "evaluate") return runEvaluate(args);
    if (cmd == "-h" || cmd == "--help" || cmd == "help") {
      printUsage();
      return 0;
    }
    std::cerr << "未知子命令: " << cmd << std::endl;
    printUsage();
    return 1;
  } catch (const std::exception& e) {
    std::cerr << "[错误] " << e.what() << std::endl;
    return 1;
  }
}
