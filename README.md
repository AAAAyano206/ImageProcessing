# ImageProcessing

图像处理实验工具集，三个子命令合为一个 CLI：

| 子命令 | 作用 |
|---|---|
| `ip lowlight` | 按物理成像模型把白天图转成暗光图，并输出配对的参考图（可直接用于暗光增强的训练/评测） |
| `ip resize` | 批量缩放，下采样用 `INTER_AREA`、保留位深与 alpha、按相对路径输出 |
| `ip evaluate` | 计算 PSNR / SSIM，支持窗口与全局两种口径，可导出 CSV |

依赖 OpenCV 4（`core`、`imgproc`、`imgcodecs`）与 C++17。

## 构建

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure   # 冒烟测试
```

macOS 上 OpenCV 可用 `brew install opencv`；Debian/Ubuntu 用 `apt install libopencv-dev`。

## 用法

### 暗光仿真

```bash
./build/ip lowlight \
  --in datasets/day \
  --out datasets/day2night \
  --exposure 0.05 \      # 曝光衰减：只拿到 5% 的光
  --gain 8 \             # 模拟增益（ISO 放大）
  --read-noise 2 \       # 读出噪声，单位是 8 位量化级
  --black-level 0 \      # 黑电平底噪
  --jpeg 90 \            # JPEG 二次压缩质量（100 表示不压）
  --noise poisson \      # poisson（泊松）或 gaussian（异方差高斯近似）
  --seed 42
```

产物：

```
datasets/day2night/
├── lowlight/     # 暗光图（jpg）
├── reference/    # 同场景正常曝光参考（png，无损）
└── params.json   # 本次仿真参数，保证可复现
```

管线顺序：`sRGB 反 gamma → 曝光衰减 → 传感器噪声 → 黑电平 → AWB → gamma 编码 → 量化/JPEG`。
噪声用异方差模型 `Var(I) = k_shot · gain · I + σ_read²`，散粒噪声随信号增大、读噪声是常数底噪，
这正是暗部信噪比差的来源；`--noise poisson` 则按电子数做泊松采样。

### 批量缩放

```bash
./build/ip resize --in datasets/raw --out datasets/resized \
  --sizes 256,512 --interp area --mode short-side --jpeg 95
```

- `--interp area|linear|cubic`：下采样默认 `area`（避免混叠），放大时自动改用三次插值
- `--mode stretch|short-side`：`stretch` 强制方形，`short-side` 按短边保比例
- 文件名格式 `<原文件名>_<尺寸>.<原扩展名>`，目录结构原样保留
- `--no-upscale` 跳过比目标尺寸还小的图；`--recursive 0` 关闭递归

### 质量评估

```bash
./build/ip evaluate --ref datasets/day2night/reference --test datasets/day2night/enhanced \
  --csv report.csv --window 7 --sigma 1.5
```

PSNR 用 `10·log10(255² / MSE)`；两图完全一致时按 100 dB 记（避免 `log10(inf)`）。
SSIM 采用标准公式 `((2μxμy+C1)(2σxy+C2)) / ((μx²+μy²+C1)(σx²+σy²+C2))`，**协方差保留符号**，
窗口口径用高斯窗 7×7（贴近 scikit-image 默认），`--global-ssim` 切换为全图统计。

## 目录结构

```
include/ip/   头文件：common（IO/枚举）、lowlight、resize、evaluate
src/          实现 + main.cpp（CLI 分发）
tests/        冒烟测试（ctest）
legacy/       改造前的单文件版本，仅作对照，不参与构建
```

## 与旧版本的主要差异

旧的三份代码各自 `main`、硬编码 Windows 桌面路径、`resize` 用 `'\\'` 切路径导致输出文件名错乱、
`lowlight` 把噪声写进了局部 `Mat` 所以噪声从未生效、`evaluate` 的 SSIM 均值/方差混用且对协方差取了 `abs()`。
现在统一为一个 CLI，尺寸/插值/噪声模型全部参数化，写盘失败会抛异常而不是静默跳过。

## License

MIT
