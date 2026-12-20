# Luma 0.13 修复：集成指南

IPA 没有源码，所以这里给的是**可直接放进原 Xcode 工程的新模块**加训练流水线，不是改好的 IPA。需要在你的工程里集成、训练模型、重新签名构建。

## 目录

```
LumaCore/      纯 Swift 决策逻辑（场景、防抖、空间、姿势、提示、审美融合、风格），无 Apple 专有框架，Linux 上已编译并通过 41 个单元测试
LumaApple/     iOS 集成代码（Vision/Core ML、拍摄设置、HDR 渲染、Metal 实时预览），依赖 Apple 框架，需在 Xcode 中编译
training/      场景模型、审美模型的数据准备、训练、导出 Core ML
docs/          逆向分析报告与本指南
```

## 1. 加入工程

1. Xcode → File → Add Package Dependencies → Add Local → 选 `LumaCore/`，加到 App target。
2. 把 `LumaApple/*.swift` 和 `LumaApple/LumaKernels.ci.metal` 拖进 App target（`HighFidelityDeveloper` 需要 iOS 18 及以上，原 App 最低 iOS 26，满足）。
3. Core Image Metal 内核构建规则（`HighFidelityDeveloper` 的 HDR 转移需要）：
   - Build Rules → 新增：Source files with names matching `*.ci.metal`，脚本：
     ```sh
     xcrun metal -c -fcikernel "${INPUT_FILE_PATH}" -o "${DERIVED_FILE_DIR}/${INPUT_FILE_BASE}.air"
     xcrun metallib -cikernel "${DERIVED_FILE_DIR}/${INPUT_FILE_BASE}.air" -o "${METAL_LIBRARY_OUTPUT_DIR}/${INPUT_FILE_BASE}.metallib"
     ```
     Output Files：`$(METAL_LIBRARY_OUTPUT_DIR)/$(INPUT_FILE_BASE).metallib`（`INPUT_FILE_BASE` 为 `LumaKernels.ci`，产物即 `LumaKernels.ci.metallib`）。
   - 没有这个 metallib 时代码会自动跳过 HDR 转移，只输出带 P3 10 bit 的 SDR 成片，不会崩溃。
4. 把 `LumaScene.mlpackage`、`LumaAesthetic.mlpackage`（luma-macos 工作流的 `luma-ipa` 产物里的 `models/`，或按 `training/README.md` 第 3 节在本地导出）拖进工程（Xcode 会编译成 `.mlmodelc`）。缺少模型时会自动退回“Vision 标签加规则”的判定，仍比 0.12 准确。

## 2. 替换点（对照 0.12 的类型）

| 0.12 | 替换为 |
| --- | --- |
| `VisionGuide.read` 里的标签收集 + `Plan.make` 的关键词判断 | `VisionAnalyzer.analyze(buffer, photometry: Photometry(light: lmLight))` → `PlanBuilder.build(...)` |
| `Stabilizer.feed` | `PlanBuilder` 内部的 `SceneStabilizer`（不要再单独做“改回旧场景名”） |
| `CameraScreen.displayedHint` / `hint` / `@State pose` | `HintPresenter.update(...)` 返回 `HintDisplay`；“切换拍摄建议”按钮调用 `cycle()`；切换前后摄或模式时调用 `resetSelection()` |
| 运动超过 0.54 改写提示 | 用 `CMMotionManager` 的陀螺仪模值传 `deviceMotion`，只显示“保持稳定”角标 |
| `Capture.configure` 里的会话/输出设置 | `HighFidelityCapture.configure(session:device:photo:video:)` |
| `requestFrame` 里的 `AVCapturePhotoSettings` | `HighFidelityCapture.settings(for:flash:fast:)` |
| `Developer.encode`（RGBA8 sRGB JPEG） | `HighFidelityDeveloper.develop(_:recipe:crop:)` |
| 拍后必裁 | `CropSelector.choose(...)`：候选里必须包含整幅，裁切要用审美分“换”分辨率，且不低于 8 MP |
| `Finder` + `Feed`（CGImage 推帧） | `LiveStyleRenderer` + `LiveStyleView`；视频输出回调里调用 `renderer.enqueue(pixelBuffer)`；风格变化时在后台调用 `setRecipe(StyleRecipe.preset(plan.style).tuned(tune))`；按住对比调用 `setCompare(0.5)` |

一帧的调用示意（分析队列，约 5 Hz）：

```swift
let a = analyzer.analyze(pixelBuffer, photometry: Photometry(light: light))
let (plan, _) = builder.build(evidence: a.evidence, people: a.people,
                              spatialInput: a.spatial, time: CACurrentMediaTime())
let display = presenter.update(time: CACurrentMediaTime(), poseHints: plan.poseHints,
                               composition: plan.composition, deviceMotion: gyroMagnitude)
// 主线程：sceneChip = plan.scene.displayName；hintChip = display.text；badge = display.badge
```

`PlanBuilder` 自己也带一个 `hints: HintPresenter`，可以直接用它，不必单独创建。

## 3. 保留原始分辨率、HDR 与色彩：检查清单

- [ ] 照片模式会话预设为 `.photo`（不要用 `.high`）
- [ ] `photo.maxPhotoDimensions` 取 `activeFormat.supportedMaxPhotoDimensions` 的最大值，每次拍摄设置相同
- [ ] `maxPhotoQualityPrioritization = .quality`；快速抓拍最多降到 `.balanced`
- [ ] 处理后格式用 HEVC（HEIF），不再用 JPEG
- [ ] `CIContext` 工作空间为 `extendedLinearDisplayP3`、`RGBAh`
- [ ] 读取用 `.expandToHDR`，写出用 `heif10Representation(…, colorSpace: displayP3, options: [.hdrImage: …])`
- [ ] “同时保留原片”保存相机原始 HEIF，不重新编码
- [ ] RAW 路径不变（ProRAW/Bayer DNG 原样保存）

验证方法：在照片 App 中查看成片信息，应为 HEIF、尺寸与原片一致（或为你选择的裁切）、色彩描述为 Display P3；在支持 HDR 的屏幕上对比高光亮度。

## 4. 模型

已经用 Hugging Face 数据在 CPU 上训练好两个模型（方法见 `training/README.md` 第 3 节）。仓库里存的是输出头（`training/models/heads/`），luma-macos 工作流会把它们和预训练骨干网络一起导出成 Core ML，与 PyTorch 逐一核对后放进产物：

| 模型 | 输入 | 输出 | 指标 |
| --- | --- | --- | --- |
| `LumaScene.mlpackage`（14 MB，8 位线性量化） | 224×224，中心裁切 | 分类器，标签为 `SceneKind` 的 rawValue | 测试集宏平均召回率 0.775；0.12 的混淆组合：建筑↔天空 2.9%、室内↔花卉 0.6%、美食↔花卉 0% |
| `LumaAesthetic.mlpackage`（84 MB，8 位调色板量化） | 224×224，等比缩放加黑边 | `score`（1–10）、`preference`、`distribution` | AVA 验证集 SRCC 0.648，众人能分出高下的图片对判断正确率 0.82 |

- 6 位量化会让输出明显偏离（审美分差到 0.5），所以用 8 位；CI 里的 Core ML 结果与 PyTorch 相比：场景最大概率差约 0.02，审美分最大差约 0.1。
- 场景模型没有 sunset（日落）的训练数据，日落仍由 `SceneFusion` 的光度规则判断；湖泊倒影↔海岸（12.7%）、街道↔建筑（8.3%）仍有混淆。
- 要达到 `training/README.md` 里定的上线标准（宏平均召回率 ≥ 0.85），需要用第 1、2 节的方式，在 GPU 上用取景器真实画面做完整微调。
- 数据集多为研究许可，商用前要换成有授权的数据重新训练。

## 5. 上线前请在真机验证

这些代码没有在 iPhone 上跑过（本环境没有 Xcode 和真机）。以下几点尤其需要实机确认：
- `CIImage(data:options: [.expandToHDR: true])` 对你的 HEIF 返回的 `contentHeadroom` 是否大于 1；
- `heif10Representation` 加 `.hdrImage` 写出的文件在照片 App 中是否显示为 HDR；
- `LiveStyleRenderer` 在 120 Hz 机型上的帧率和发热，必要时把 `preferredFramesPerSecond` 降到 24；
- `HintPresenter`、`SceneStabilizer` 的时间常数是否合手（都在 `Config` 里，可调）。
