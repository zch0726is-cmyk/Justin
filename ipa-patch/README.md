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
| 没有专用场景模型 | 打包 `LumaVision.mlmodelc`，与 App 自己的分类请求放在同一次 Vision 调用里运行；场景输出头把握 ≥ 60% 时由它决定关键词组（判为室内、人像等时不保留任何风光/美食/城市关键词） | `-[VNImageRequestHandler performRequests:error:]` |
| 审美模型没有被调用 | App 拍后会用 Apple 的审美评分比较 AI 裁切、宽松裁切、整幅三种候选（差 0.04 以上才换）。注入库把 LumaVision 的审美、构图、光线、人像四个分数融合进这个分数（仍在 −1…1 的刻度上，Apple 原分占 40%），所以“审美复核”和裁切选择用的是新模型 | `-[VNImageAestheticsScoresObservation overallScore]` |
| 人像闭眼、虚焦照片仍可能被选中 | 连拍挑选用的人脸拍摄质量分乘上睁眼概率（LumaVision 的眼睛输出头在人脸框上运行，最多 4 张脸）：闭眼的帧分数降到 1/4 | `-[VNFaceObservation faceCaptureQuality]` |
| 没有深度的照片不能虚化背景 | App 的虚化只读取照片自带的视差图和人像蒙版，普通照片、非人像模式拿不到就“保留背景”。注入库在两者缺失时补上：视差用 `LumaDepth.mlmodelc`（Depth Anything V2 Small）估计，人像蒙版用 Vision 精确人像分割；App 自己的“景深与人像蒙版”合成逻辑不变 | `-[CIImage initWithData:options:]`（只在原来返回 nil 时介入） |
| JPEG 拍摄 | 改为 HEVC/HEIF 拍摄（10 bit、P3，“保留原片”直接保存该文件） | `-[AVCapturePhotoSettings init]` 和 RAW+成片构造方法 |
| sRGB 处理截断色域 | sRGB 工作空间改为扩展 sRGB、半精度浮点（0.12 风格的计算方式保持不变） | `-[CIContext initWithOptions:]` |
| 8 bit sRGB JPEG 成片 | 成片渲染改为 16 bit Display P3，容器改为 HEIC | `createCGImage:…` 与 `0x100073e38` 处的 `"public.jpeg"` 字符串 |

注入库通过 `LC_LOAD_WEAK_DYLIB @executable_path/Frameworks/LumaFix.dylib` 加载，只处理来自 App 自身代码的调用。

**六个模型怎么分工**：场景、审美、构图、光线、人像五个都是 LumaVision 的输出头，共用一个冻结的 CLIP ViT-B/32 骨干，一次推理全部算出（约 86 MB，8 位调色板）；深度是单独的 `LumaDepth`（约 25 MB，8 位）。各模型的数据和指标见 `training/README.md` 第 4 节。

**调度**：
- 取景器：LumaVision 最多 5 次/秒，设备发热到 fair 降到约 3 次/秒，serious 降到 1 次/秒，critical 停用（回到 0.12 的 Vision 标签加规则）；低电量模式再减半。两次推理之间沿用 1.5 秒内的上次场景结果。
- 拍后：审美融合、人脸睁眼在 App 原本的拍后分析里顺带运行（App 只在拍后做这一步，取景时不额外计算）。
- 深度模型在启动 4 秒后于后台加载，只在 App 读取视差且照片没有视差时运行；收到内存警告时释放，下次用到再加载。
- 模型缺失、加载失败或推理失败时，每个钩子都原样返回 App 自己的结果。

**没有修好的**：场景防抖器“整份方案先换、场景名再改回”的不一致；成片的 HDR 增益图；姿势、构图提示的文案和触发条件（写死在二进制里，模型只能影响场景判断和拍后选择，不能新增提示）。这些需要源码级修改，见 `docs/luma-0.13-integration.md`。

## 用法

推送到 `claude/**` 分支会自动运行 GitHub Actions（也可以在 Actions 页面手动运行 luma-macos）。完成后在该次运行的 **Artifacts** 中下载 `luma-ipa`，里面是：

- `Luma-0.12.1-unsigned.ipa`：未签名，需要用自己的证书签名后安装（Xcode、Sideloadly、AltStore 等，注入的 dylib 也要一并签名，这些工具默认会处理）
- `LumaFix.dylib`、`LumaVision.mlmodelc`、`LumaDepth.mlmodelc`、`LumaKernels.ci.metallib`、`models/`（两个 Core ML 模型及核对结果）、`logs/`（各步骤日志、Vision 标签对照表、模拟器启动报告、Core ML 与 PyTorch 的比对结果）

本地也能打补丁（Linux 或 macOS，只用到 Python 标准库；dylib 必须在 macOS 上编译）：

```sh
python3 ipa-patch/patch_ipa.py --ipa ipa-patch/input/Luma-0.12-unsigned.ipa \
    --dylib build/LumaFix.dylib --model build/LumaVision.mlmodelc --model build/LumaDepth.mlmodelc \
    --out build/Luma-0.12.1-unsigned.ipa
python3 ipa-patch/patch_ipa.py ... --no-dylib            # 只打二进制补丁
python3 -m unittest discover -s ipa-patch/tests -p 'test_*.py'
```

每个补丁都会先核对原始字节，不是 0.12.0 build 11 就拒绝修改，什么也不写。

## 验证范围

- 补丁后的指令已经反汇编核对，`"public.heic"` 字符串由测试解码确认
- CI 会在模拟器里启动补丁后的 App，检查注入库是否加载、钩子是否装上，并用自检（`LUMAFIX_SELFTEST=1`）在模拟器上跑一遍 LumaVision、LumaDepth 推理；模拟器没有相机，**拍摄、HEIF 输出、场景识别、虚化效果和真机上的速度、发热必须在真机上验证**
- 私有仓库使用 macOS 运行器按 10 倍分钟数计费，每次运行约 10–20 分钟
