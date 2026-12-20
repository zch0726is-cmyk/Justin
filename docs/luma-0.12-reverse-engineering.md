# 映光 Luma 0.12.0 逆向分析报告

对象：`Luma-0.12-unsigned.ipa`（版本 0.12.0，build 11，Bundle ID `com.example.LumaFrame`，最低 iOS 26.0，Xcode 27.1 / iOS 27.1 SDK 构建）。
IPA 里只有 arm64 可执行文件（2.5 MB）、图标和 `Assets.car`，**没有源代码，也没有任何 Core ML 模型**。

以下结论全部来自静态分析（Swift 元数据、符号表、反汇编），文中地址可在 `llvm-objdump -d --macho Luma` 中核对。
没有在真机上运行验证，标为“推断”的地方是根据代码结构得出的判断。

## 1. 架构概览

| 模块（Swift 类型） | 作用 |
| --- | --- |
| `Capture`（NSObject） | AVCaptureSession、拍照、录像、保存、分析调度 |
| `VisionGuide.read(_:iso:seconds:bias:still:mode:)` @ `0x100076b08`（约 33 KB） | 每帧分析：Vision 请求 + C 光度测量，产出 `Reading` |
| `Plan.make(Reading)` @ `0x100064360` | 由 `Reading` 判定场景，生成建议、姿势、裁切 |
| `Stabilizer.feed(Plan, Reading)` @ `0x100065ca8` | 场景防抖 |
| `CameraScreen.hint` / `displayedHint` @ `0x10001b638` / `0x10001bf70` | 取景器提示文案 |
| `Developer` / `Recipe` / `Bokeh` | 成片调色、虚化、编码 |
| C 函数 `lmScore` / `lmMotion` / `lmShift`，结构体 `LMLight` | 光度、天空、地平线、运动等测量 |

链接的框架里**没有 CoreML**。用到的 Vision 请求：`VNClassifyImageRequest`、`VNDetectFaceRectanglesRequest`、`VNDetectFaceLandmarksRequest`、`VNDetectFaceCaptureQualityRequest`、`VNDetectHumanBodyPoseRequest`、`VNGenerateAttentionBasedSaliencyImageRequest`、`VNGeneratePersonSegmentationRequest`、`VNCalculateImageAestheticsScoresRequest`。
也就是说，0.12 的“场景识别”不是训练出来的模型，而是 Apple 通用分类标签加关键词规则；“审美”直接使用 Apple 的 `overallScore`。

## 2. 场景误判的根因

### 2.1 标签被拼成一个字符串，再做子串匹配

`VisionGuide.read` 中：

```
0x100078134  cmp x0, #0xc           ; results.prefix(12)
0x1000781a4  0.15                   ; filter { $0.confidence > 0.15 }
0x1000782a8  identifier             ; map(\.identifier)
0x10007ee4c  joined(separator: " ")
0x10007ee68  lowercased()           ; → Reading.labels: String
```

`Plan.make` 随后对这个字符串依次调用 `StringProtocol.contains`（`0x100064740` 起）：

| 顺序 | 关键词表（地址） | 结果 |
| --- | --- | --- |
| 1 | `sea, lake, sky, beach, mountain, water, landscape, forest, plant, flower`（`0x1000bf968`） | 风光 |
| 2 | `food, dish, fruit, cake, meal, coffee`（`0x1000bfa28`） | 美食 |
| 3 | `building, architecture, street, city`（`0x1000bfaa8`） | 城市/建筑 |

由此产生的误判：

1. **子串误命中**：`skyscraper`、`skyline` 含 `sky` → 城市被判成风光；`houseplant`、`power_plant` 含 `plant`；`watercraft`、`water_bottle` 含 `water`；`seat`、`seal` 含 `sea`。标签之间用空格拼接，还可能跨标签拼出关键词。
2. **按表的顺序决定，不看置信度**：只要前 12 个结果里有一个置信度 0.16 的 `plant`，就会压过置信度 0.9 的 `food`，因为风光表最先检查。
3. **阈值太低**：top-12 加 0.15 阈值，会引入大量弱标签。
4. **没有利用主体关系**：人脸、人体的大小只用于人像/合影，没有区分“风景里的小人”和“人像”。

### 2.2 防抖器让标签和内容不一致

`Stabilizer`：`live: Plan`、`pending: String`、`count: Int`。`feed` 的流程（推断自 `0x100065ca8`–`0x1000664e0`）：

1. `key = 风格名 + plan.scene`；与 `pending` 不同就重置 `count = 0`；然后 `count += 1`。
2. **每一帧都用新 Plan 整体覆盖 live**（`memcpy 0x218` 字节，`0x100065ee4`–`0x100065ef0`），只对 EV、对焦点等做平滑。
3. `count > 1`（`0x100066390`）就接受新场景；否则只把 `scene`（偏移 `0xe8`）和 `look`（`0xf8`）**改回旧值**，并把裁切重置为整幅（`0x10006645c`）。

后果：场景芯片显示的是旧场景，但建议、姿势列表、取景框来自尚未确认的新场景，两者对不上；连续 2 帧一致就切换，标签容易来回跳；未确认的帧还会把裁切清零，取景框跟着闪。

## 3. 姿势提示失效的根因

### 3.1 默认不显示姿势

`displayedHint`（`0x10001bf70`）的逻辑：

```
guard !plan.poses.isEmpty, !<某个开关>, pose >= 1 else { return hint }   // 0x10001c070 / 0x10001c090 / 0x10001c0d0
let k = pose % (plan.poses.count + 1)                                     // 0x10001c18c–0x10001c194
if k == 0 { return hint }
return plan.poses[k - 1]                                                  // 0x10001c230
```

`@State pose` 初始值为 0（初始化闭包在 `0x10003f988`）。**用户不点“切换拍摄建议”，姿势提示永远不显示**，看起来就像功能失效。

### 3.2 选中项随列表长度跳变

`pose % (count + 1)` 依赖每帧都会变的 `poses.count`。人轻微移动、某帧关键点没检测到，列表长度就会变，用户选中的那条随之变成另一条或退回通用提示。

### 3.3 运动阈值盖掉提示

`hint` getter（`0x10001ba28`）：`LMLight.motion > 0.54` 时整条提示被替换为“动态抓拍，AI 暂不裁切”。`requestFrame`（`0x10004e770`）也用同一阈值降低拍摄质量优先级。被拍的人在摆姿势时本来就会动，这个分数经常越线，姿势提示被整条盖掉。

### 3.4 关键点阈值高、没有时间平滑

人体关键点用 0.35 的置信度门限（`0x100077e00`），姿势规则逐帧计算，没有持续性判断。再叠加 2.2 的整体覆盖，提示会频繁闪烁或消失。

## 4. 分辨率、HDR 与色彩损失

| 环节 | 0.12 的做法（地址） | 损失 |
| --- | --- | --- |
| 拍摄格式 | `AVVideoCodecKey: AVVideoCodecType.jpeg`（`0x10004e854`） | 8 bit；没有 HEIF 增益图（HDR gain map） |
| 会话预设 | 同时用到 `.high` 和 `.photo`（`0x100049a10` / `0x100049aa4`） | `.high` 是视频预设，部分机型会限制照片尺寸（推断） |
| 处理色彩空间 | `CIContext` 工作色彩空间 = sRGB（`Recipe.context` `0x10006fe8c`） | 非线性、窄色域处理，Display P3 被压进 sRGB |
| 输出 | `createCGImage(format: kCIFormatRGBA8, colorSpace: sRGB)`（`0x100073e04`）→ `CGImageDestination("public.jpeg")`（`0x100073e44`） | 8 bit sRGB JPEG，HDR 和广色域全部丢失 |
| 裁切 | “拍摄后裁到取景框”，`Developer.reviewCrop` 只做审美复核 | 像素直接丢掉，有时收益很小 |

元数据（Exif、GPS、TIFF、MakerApple、IPTC）有复制，这一点是对的。

## 5. 取景器

取景器帧通过 `Finder._frame: Published<CGImage?>` 推给 SwiftUI，也就是每帧在 CPU 侧生成 CGImage。`Capture` 里有 `previewRecipe: Recipe?` 和一个预览用 `CIContext`，但静态分析无法确认主取景器是否实时套用与成片相同的风格。无论是否套用，CGImage 推帧方式都无法显示 EDR 高光，性能开销也大。

## 6. 修复方向（实现见仓库）

| 问题 | 修复 | 代码 |
| --- | --- | --- |
| 场景子串匹配、按顺序判定 | 整词/整标识匹配加置信度加权；训练专用场景模型；与光度、主体、空间证据在对数空间联合判定 | `LumaCore/SceneTaxonomy.swift`、`SceneFusion.swift`、`training/scene` |
| 防抖不一致 | 概率 EMA + 迟滞 + 持续时间；只输出“已确认场景”，整份方案都由已确认场景生成 | `SceneStabilizer.swift`、`PlanBuilder.swift` |
| 姿势默认不显示、跳变、被运动覆盖 | 自动显示最高优先级提示；按 id 记住用户选择；运动只显示角标；出现/消失有迟滞 | `HintPresenter.swift`、`PoseAdvisor.swift` |
| 主体/背景/光线/空间 | 三分点偏移、头顶留白、视线空间、地平线、光线方向（顺/侧/逆/平）、主体背景亮度比、景深分离、边缘杂物 | `SpatialAnalysis.swift` |
| 分辨率/HDR/色彩 | HEVC/HEIF、最大照片尺寸、`.quality`；线性 P3 float16 处理；读增益图并为成片重新生成增益图；10 bit HEIF P3 输出；裁切必须值得损失的像素且不低于 8 MP | `LumaApple/HighFidelity*.swift`、`CropSelector` |
| 审美 | 专业评分分布（EMD）加人工偏好对（Bradley–Terry）双头模型，再与 Apple 分数、构图、技术分融合 | `training/aesthetic`、`AestheticFusion.swift` |
| 实时风格预览 | Metal 加 CoreImage，与成片共用同一个 3D LUT；EDR；按住对比原片 | `LiveStylePreview.swift`、`StyleRecipe.swift` |
