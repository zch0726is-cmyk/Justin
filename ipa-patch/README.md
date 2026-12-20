# ipa-patch：在不改源码的前提下修补 Luma 0.12 IPA

原 IPA 没有源码，所以 0.13 的完整修复（`LumaCore/`、`LumaApple/`）只能集成进 Xcode 工程后重新构建。
这个目录走另一条路：直接修改已编译的 0.12 IPA，产出 **Luma 0.12.1（未签名）**，由 GitHub macOS 虚拟机构建（`.github/workflows/luma-macos.yml`）。

## 改了什么

| 问题 | 修补方式 | 位置 |
| --- | --- | --- |
| 姿势提示默认不显示 | `k = pose % (n+1)` 改为 `(pose+1) % (n+1)`，并去掉 `pose >= 1` 判断：默认显示第一条姿势提示，每点一次切到下一条，轮完一圈回到通用提示 | 二进制 `0x10001c0d0` 等 3 条指令 |
| 运动时提示被整条替换 | 运动阈值 0.54 → 0.85 | `0x10001ba24` |
| 弱标签决定场景 | 前 12 个标签且置信度 > 0.15 → 前 8 个且 > 0.25 | `0x100078134`、`0x1000781a0` |
| 子串误判（skyscraper→sky 等） | 注入库把每个 Vision 标签改写成规范词，只有整词才命中关键词（`LumaFix/LumaLabels.c`） | `-[VNClassificationObservation identifier]` |
| 按表顺序决定、不看置信度 | 注入库按置信度累计风光/美食/城市三组得分，丢掉落败组的标签 | `-[VNClassifyImageRequest results]` |
| 没有专用场景模型 | 把用 Hugging Face 数据训练的 `LumaScene.mlmodelc` 打包进 App，与 App 自己的分类请求一起运行；模型把握 ≥ 60% 时由它决定关键词组（判为室内、人像等时不保留任何风光/美食/城市关键词） | `-[VNImageRequestHandler performRequests:error:]` |
| JPEG 拍摄 | 改为 HEVC/HEIF 拍摄（10 bit、P3，“保留原片”直接保存该文件） | `-[AVCapturePhotoSettings init]` 和 RAW+成片构造方法 |
| sRGB 处理截断色域 | sRGB 工作空间改为扩展 sRGB、半精度浮点（0.12 风格的计算方式保持不变） | `-[CIContext initWithOptions:]` |
| 8 bit sRGB JPEG 成片 | 成片渲染改为 16 bit Display P3，容器改为 HEIC | `createCGImage:…` 与 `0x100073e38` 处的 `"public.jpeg"` 字符串 |

注入库通过 `LC_LOAD_WEAK_DYLIB @executable_path/Frameworks/LumaFix.dylib` 加载，只处理来自 App 自身代码的调用。

**没有修好的**：场景防抖器“整份方案先换、场景名再改回”的不一致；人像与风景中小人的区分；成片的 HDR 增益图；审美模型（0.12 的代码没有地方调用它）。这些需要源码级修改，见 `docs/luma-0.13-integration.md`。

## 用法

推送到 `claude/**` 分支会自动运行 GitHub Actions（也可以在 Actions 页面手动运行 luma-macos）。完成后在该次运行的 **Artifacts** 中下载 `luma-ipa`，里面是：

- `Luma-0.12.1-unsigned.ipa`：未签名，需要用自己的证书签名后安装（Xcode、Sideloadly、AltStore 等，注入的 dylib 也要一并签名，这些工具默认会处理）
- `LumaFix.dylib`、`LumaScene.mlmodelc`、`LumaKernels.ci.metallib`、`training/models/`（两个 Core ML 模型）、`logs/`（各步骤日志、Vision 标签对照表、模拟器启动报告、Core ML 与 PyTorch 的比对结果）

本地也能打补丁（Linux 或 macOS，只用到 Python 标准库；dylib 必须在 macOS 上编译）：

```sh
python3 ipa-patch/patch_ipa.py --ipa ipa-patch/input/Luma-0.12-unsigned.ipa \
    --dylib build/LumaFix.dylib --out build/Luma-0.12.1-unsigned.ipa
python3 ipa-patch/patch_ipa.py ... --no-dylib            # 只打二进制补丁
python3 -m unittest discover -s ipa-patch/tests -p 'test_*.py'
```

每个补丁都会先核对原始字节，不是 0.12.0 build 11 就拒绝修改，什么也不写。

## 验证范围

- 补丁后的指令已经反汇编核对，`"public.heic"` 字符串由测试解码确认
- CI 会在模拟器里启动补丁后的 App，检查注入库是否加载、钩子是否装上；模拟器没有相机，**拍摄、HEIF 输出和场景识别必须在真机上验证**
- 私有仓库使用 macOS 运行器按 10 倍分钟数计费，每次运行约 10–20 分钟
