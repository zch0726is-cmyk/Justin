# Justin

代码分析。当前内容：映光 Luma 0.12 相机 App 的逆向分析与 0.13 修复方案。

| 目录 | 内容 |
| --- | --- |
| `docs/luma-0.12-reverse-engineering.md` | 0.12 场景误判、姿势提示失效、分辨率/HDR/色彩损失的根因（附二进制地址） |
| `docs/luma-0.13-integration.md` | 把修复模块集成进原 Xcode 工程的步骤与检查清单 |
| `LumaCore/` | 纯 Swift 决策层：场景融合与防抖、主体/背景/光线/空间联合分析、姿势建议、提示呈现、审美融合、裁切选择、风格配方（3D LUT） |
| `LumaApple/` | iOS 集成：Vision + Core ML 分析、高保真拍摄设置、HDR/P3 10 bit 成片、Metal 实时风格预览 |
| `training/` | 全场景识别模型、审美模型（专业评分 + 人工偏好）的训练与 Core ML 导出 |

```
cd LumaCore && swift test                      # 41 个测试
cd training && python -m unittest discover -s tests
```

说明：原 IPA 不含源码，这里没有可直接安装的新 IPA；模型需要按 `training/README.md` 自行准备数据训练；`LumaApple/` 需要在 Xcode 中编译并在真机上验证。
