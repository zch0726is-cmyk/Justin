# Luma 0.13 修复：集成指南

IPA 没有源码，所以这里给的是**可直接放进原 Xcode 工程的新模块**加训练流水线，不是改好的 IPA。需要在你的工程里集成、训练模型、重新签名构建。

## 目录

```
LumaCore/      纯 Swift 决策逻辑（场景、防抖、空间、姿势、提示、审美融合、风格），无 Apple 专有框架，Linux 上已编译并通过 41 个单元测试
LumaApple/     iOS 集成代码（Vision/Core ML、拍摄设置、HDR 渲染、Metal 实时预览），依赖 Apple 框架，需在 Xcode 中编译
training/      六个模型（场景、审美、构图、光线、人像、深度）的数据准备、训练、导出 Core ML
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
4. 把 `LumaVision.mlpackage`、`LumaDepth.mlpackage`（luma-macos 工作流的 `luma-ipa` 产物里的 `models/`，或按 `training/README.md` 第 4 节在本地导出）拖进工程（Xcode 会编译成 `.mlmodelc`）。`LumaApple/LumaModelRunners.swift` 负责调用：`SceneModelRunner`、`AestheticModelRunner` 读 LumaVision，`DepthEstimator` 读 LumaDepth。缺少模型时会自动退回“Vision 标签加规则”的判定，仍比 0.12 准确。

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

六个模型都已用 Hugging Face 数据在 CPU 上训练好（方法、数据和完整指标见 `training/README.md` 第 4 节）。其中五个是同一个 Core ML 模型的输出头，深度单独一个：

| 模型 | 文件 | 输出 | 测试集指标 |
| --- | --- | --- | --- |
| 场景 | `LumaVision`：`scene` | 18 类概率，顺序同 `SceneKind` | 宏平均召回率 0.812（旧模型在同一批照片上 0.792） |
| 审美 | `LumaVision`：`aesthetic` | AVA 均分（1–10）、偏好 log-odds、标准分 | 完整 AVA 测试集 SRCC 0.689（旧模型 0.644）；单个新主干的偏好对正确率 0.83（旧 0.81） |
| 构图 | `LumaVision`：`composition` | 取景分（第 0 项，来自取景模型）；AADB 总分、三分法、平衡、对称、重复、主体、景深 | AADB 总分 SRCC 0.666；同图取景排序 SRCC GAIC 0.627、CPC 0.607 |
| 取景 | `LumaVision`：`framing` | 取景分标准分；缩放（想要的线性比例的对数，+ 为推近）；要更广、要更紧（≥ 1.25 倍）的概率 | 缩放 SRCC 0.626，需要调整时方向正确 88%；“要更广”精确率 0.66 |
| 光线 | `LumaVision`：`lighting` | AADB 光线；SPAQ 质量、亮度、色彩、对比、噪点、清晰度；KonIQ 质量；6 种光线条件概率 | SPAQ 6 项平均 SRCC 0.837（旧 0.812），KonIQ 0.846（旧 0.824），光线条件准确率 0.929（旧 0.918） |
| 人像 | `LumaVision`：`portrait` | 人像审美标准分；睁眼概率（在人脸框上运行） | TAD66K 人像 SRCC 0.591（旧 0.558）；睁眼在合成人脸测试集上 1.00 |
| 深度 | `LumaDepth` | 518×392 相对视差（近 = 1，远 ≈ 0） | 未重新训练，直接用 Depth Anything V2 Small |

- LumaVision 的输入是 224×224，等比缩放加黑边（Vision `.scaleFit`），约 86 MB（8 位调色板）；LumaDepth 的输入是 518×392 横图（竖图先旋转），约 25 MB（8 位）。CI 会用 Core ML 运行两个模型，与 PyTorch 参考输出比对（`training/hf/coreml_check.py`）。
- 融合审美分（`VisionHeads.fusedZ`，与 0.12.1 注入库的 `luma_fused_z` 同一公式）：无人物时 审美 0.40 + 构图 0.35 + 光线 0.25；有人物时 审美 0.30 + 构图 0.25 + 光线 0.20 + 人像 0.25（人像项含 20% 景深），两者按人物概率 0.3–0.7 平滑过渡；夜景的光线项更看重清晰度。
- 取景器里的调度建议与注入库一致（`ipa-patch/LumaFix/LumaPolicy.c`）：模型在单独队列上异步运行、只算最新帧，按发热状态、低电量和实测耗时降频，场景结果时间平滑加回滞，连续失败自动熔断。
- 所有输出头现在由 LumaJudge 给出：同一次骨干推理里取多层特征，旧头和两轮训练的四个主干按头融合（`training/README.md` 第 4 节），每个头在测试集上都比旧模型好；输出格式、顺序和标准分含义不变。
- **跟拍与点物体构图**（0.12.1 注入库里已实现，源码版建议同样做成独立模式）：`LumaMotion`（运动预测，`training/README.md` 第 5 节）+ `luma_follow_step`（虚拟机位：留出运动方向的空间、平滑、提示转手机）+ `luma_compose_candidates`（点物体后用取景模型给 9 种取景打分）。源码版里可以直接把“跟拍”加进 `Mode`，并用 `AVCaptureDevice` 的手动对焦点和 `Framing.keep` 接上点选的物体。
- **镜头选择**（`Framer.zoom` 的替换建议，与注入库 `luma_lens_band` 同一规则）：默认主摄；`framing` 平滑后持续约 1 秒要求更广（想要的倍率 ≤ 主摄 0.78 倍且“要更广”> 0.6）才用超广角；持续约 1.2 秒要到长焦倍率才用长焦；换镜头后至少停 2 秒；取景模型认为画面合适时不再往回拉。源码版里还应把 0.5× 从“吸附镜头”里去掉，并让“主体框碰边就不推近”只在用户手动选了超广角时生效。
- 已知短板：取景模型的“要更紧”判断很弱（训练数据是已拍好的照片，表达不了比整张照片紧很多的取景），长焦仍主要靠规则推近；睁眼数据是 AI 生成的人脸，真实照片会更难；夜景城市召回率只有 0.42；深度模型给的是相对深度，没有尺度。
- 这些模型的水平是“公开数据集上的平均人类评分”，不等于专业摄影师。要往专业水平靠，需要有授权的专业作品与专家评分，以及用户在 App 里的真实选择，在 GPU 上做完整微调（第 1、2 节的流程）。
- 数据集多为研究许可，商用前要换成有授权的数据重新训练。

## 5. 上线前请在真机验证

这些代码没有在 iPhone 上跑过（本环境没有 Xcode 和真机）。以下几点尤其需要实机确认：
- `CIImage(data:options: [.expandToHDR: true])` 对你的 HEIF 返回的 `contentHeadroom` 是否大于 1；
- `heif10Representation` 加 `.hdrImage` 写出的文件在照片 App 中是否显示为 HDR；
- `LiveStyleRenderer` 在 120 Hz 机型上的帧率和发热，必要时把 `preferredFramesPerSecond` 降到 24；
- `HintPresenter`、`SceneStabilizer` 的时间常数是否合手（都在 `Config` 里，可调）；
- LumaVision（每秒最多 5 次）和 LumaDepth 在真机上的耗时、发热与内存，必要时调低取景器里的推理频率。
