# Justin

代码分析。当前内容：映光 Luma 0.12 相机 App 的逆向分析与 0.13 修复方案。

| 目录 | 内容 |
| --- | --- |
| `docs/luma-0.12-reverse-engineering.md` | 0.12 场景误判、姿势提示失效、分辨率/HDR/色彩损失的根因（附二进制地址） |
| `docs/luma-0.13-integration.md` | 把修复模块集成进原 Xcode 工程的步骤与检查清单 |
| `LumaCore/` | 纯 Swift 决策层：场景融合与防抖、主体/背景/光线/空间联合分析、姿势建议、提示呈现、审美融合、裁切选择、风格配方（3D LUT） |
| `LumaApple/` | iOS 集成：Vision + Core ML 分析、高保真拍摄设置、HDR/P3 10 bit 成片、Metal 实时风格预览 |
| `training/` | 六个模型的训练与 Core ML 导出：场景、审美（专业评分 + 人工偏好）、构图、光线、人像、深度；`training/hf/` 是用 Hugging Face 数据在 CPU 上训练的快速路径 |
| `training/models/` | 训练好的输出头（`heads/vision_heads.pt`：场景、审美、构图、光线、人像）、评估指标和 Core ML 核对用的参考输出。完整的 `LumaVision.mlpackage`（约 86 MB）和 `LumaDepth.mlpackage`（深度）由 CI 导出并核对，在 Artifacts 里下载 |
| `ipa-patch/` | 不改源码直接修补 0.12 IPA：二进制补丁 + 注入的 `LumaFix.dylib` + 打包 LumaVision、LumaDepth 两个模型（六个模型接入 App 已有的场景判断、拍后审美复核与裁切、连拍挑选、背景虚化），产出 0.12.1 |
| `.github/workflows/luma-macos.yml` | 在 GitHub macOS 虚拟机上构建、检查并产出补丁后的 IPA |

```
cd LumaCore && swift test                      # 41 个测试
cd training && python -m unittest discover -s tests
```

说明：
- 补丁后的 IPA（未签名）由 GitHub Actions 的 luma-macos 工作流产出，在该次运行的 Artifacts（`luma-ipa`）中下载，用自己的证书签名后安装。
- 完整的 0.13 修复需要把 `LumaCore/`、`LumaApple/` 集成进原 Xcode 工程（见 `docs/luma-0.13-integration.md`）。
- 模型用研究许可的数据集训练，商用前需要换成有授权的数据重新训练。拍摄、HEIF 输出、场景识别都必须在真机上验证。
