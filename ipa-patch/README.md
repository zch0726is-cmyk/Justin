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
| AI 构图偏爱超广角、很少用主摄和长焦，画面来回调整 | 0.12 的 AI 构图（`Capture.direct` → `Framer.zoom`）只会在理想取景框装不下时拉远，而主体框碰到画面边缘时又从不推近；显示 0.5× 既是下限又是吸附点，于是一路滑到超广角后停在那里。注入库只在这一个调用点替换变焦范围：下限默认是主摄（1×），只有 LumaVision 的取景输出头持续约 1 秒认为需要更广（≥ 1.25 倍）时才放开超广角，持续认为要到长焦的焦距时才把下限抬到长焦；取景输出头认为画面已经合适时，把下限抬到当前倍率略下（在 App 自己的死区以内），画面不再往回拉；推近仍由 App 决定（它会保住主体）。手动捏合、镜头按钮不受影响 | `-[AVCaptureDevice minAvailableVideoZoomFactor]`（只在 `0x10004c584` 这一处调用时介入） |
| JPEG 拍摄 | 改为 HEVC/HEIF 拍摄（10 bit、P3，“保留原片”直接保存该文件） | `-[AVCapturePhotoSettings init]` 和 RAW+成片构造方法 |
| sRGB 处理截断色域 | sRGB 工作空间改为扩展 sRGB、半精度浮点（0.12 风格的计算方式保持不变） | `-[CIContext initWithOptions:]` |
| 8 bit sRGB JPEG 成片 | 成片渲染改为 16 bit Display P3，容器改为 HEIC | `createCGImage:…` 与 `0x100073e38` 处的 `"public.jpeg"` 字符串 |

注入库通过 `LC_LOAD_WEAK_DYLIB @executable_path/Frameworks/LumaFix.dylib` 加载，只处理来自 App 自身代码的调用。

**六个模型怎么分工**：场景、审美、构图（含新的取景模型：画面好不好、该推近还是拉远，拍后裁切选择也用它的取景分）、光线、人像五个都是 LumaVision 的输出头，共用一个冻结的 CLIP ViT-B/32 骨干，一次推理全部算出（各输出头读骨干多层的特征，审美另有一个专门的主干，按头和旧头融合；审美在完整 AVA 测试集上 SRCC 0.689，旧版 0.644）（约 86 MB，8 位调色板）；深度是单独的 `LumaDepth`（约 25 MB，8 位）。各模型的数据和指标见 `training/README.md` 第 4 节。

**调度与架构**（`LumaFix/LumaModels.m`，决策规则在纯 C 的 `LumaFix/LumaPolicy.c`，有单元测试 `tests/test_policy.c`）：
- **取景器不再等模型**：App 每帧先把画面做成 CGImage 再交给 Vision。注入库记住这张图，到点时在自己的队列上跑 LumaVision，和 App 自己的 Vision 请求并行；同一时间只跑一帧，忙时来的帧直接跳过（只算最新的）。App 的取景分析不再因为模型变慢。
- **场景不闪烁**：场景概率按时间平滑（时间常数 0.5 秒），并带回滞：要切到新场景，新场景得分须 ≥ 0.6 且领先当前 0.15；当前场景跌破 0.45 或 1.5 秒没有新结果时，交回 App 自己的标签判断。单帧误判不会让场景来回跳。
- **按设备状态自适应**：最多每 0.2 秒一次；设备温热 0.35 秒、发热 1 秒、过热停用；低电量模式再减半；并按实测耗时限制模型最多占约 1/3 的时间，较慢的机型会自动降频，不会卡顿。
- **熔断**：任一路径（取景、拍后评分、人脸、深度）连续失败 3 次就停用 30 秒，再失败 60 秒……最长 5 分钟，期间 App 完全按原来的方式工作。
- **启动与内存**：LumaVision 启动时在后台加载并预热（先跑一次空白图，首帧不再卡编译）；App 进入后台 30 秒后释放，回到前台再加载。LumaDepth 只在可能用到时加载：拍完照之后，或取景中人物占比高（多半要拍人像）；2 分钟没用、进入后台或内存警告时释放。
- **拍后评分**：审美、构图、光线、人像融合成一个分数（苹果原分占 40%）。有人物时平滑过渡到人像公式，避免同一张照片的两个裁切因为人物概率在 0.5 附近而落到不同公式；夜景更看重清晰度。
- **人脸**：太小的脸（短边不到画面 5%）不跑睁眼判断，眼睛只有几个像素，判断不可靠。
- **深度虚化更贴边**：估计出的视差图以照片为引导做保边上采样（`CIEdgePreserveUpsampleFilter`，长边 1024），虚化边缘跟着主体轮廓走，而不是模型的 518×392 网格。同一张照片的视差和人像蒙版会缓存，切换风格重新渲染时不再重算。
- **镜头选择**（`LumaFix/LumaLens.m`，规则是 `LumaPolicy.c` 的 `luma_lens_band`）：取景器每次推理都把取景输出头的结果（取景分、想要的缩放、要更广/更紧的概率）按时间平滑（0.6 秒），换算成“想要的显示倍率”。默认下限是主摄；想要的倍率持续 1 秒低于主摄的 0.78 倍且“要更广”概率 > 0.6（验证集上这时约 70% 确实该拉远）才用超广角，回到主摄的 0.9 倍以上或概率跌破 0.3 再收回；持续 1.2 秒达到长焦倍率的 0.9 倍且“要更紧”概率 > 0.4 才用长焦，跌破 0.7 倍再退回（取景模型很少有把握要更紧，所以长焦主要还是 App 自己从主摄往上推近：以前它卡在超广角推不动，现在从主摄起步）。取景模型认为画面合适（“保持”概率 ≥ 0.6、想要的倍率就在当前附近）时，不让 App 往回拉。每次换镜头后至少停留 2 秒；1.5 秒没有新结果就回到主摄下限（模型没加载、过热停用时就是“默认主摄”）。App 自己的门槛（连续 3 帧、两次变焦至少隔 1.6 秒、晃动时不动）全部保留。只在调用点地址和那里的指令都对得上时才启用，换了别的构建就不介入。
- **可观察**：运行中每 30 秒在系统日志里输出一行 `LumaFix stats:`（各路径次数、平均耗时、跳过数、当前场景组、镜头选择与换镜头次数、发热状态）。

**没有修好的**：App 的“保留主体”规则仍然优先：主体框已经碰到画面两边时（比如风光的整条地平线），App 不会推近，注入库也不会强行推近（那会切掉主体），这时如果正在用超广角，要等画面内容变了或手动切换；场景防抖器“整份方案先换、场景名再改回”的不一致；成片的 HDR 增益图；姿势、构图提示的文案和触发条件（写死在二进制里，模型只能影响场景判断和拍后选择，不能新增提示）。这些需要源码级修改，见 `docs/luma-0.13-integration.md`。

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
