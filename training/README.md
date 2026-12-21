# 训练：场景、审美、构图、光线、人像、深度模型

第 1、2 节是 GPU 完整微调流程（数据要自己准备）；第 3、4 节是用 Hugging Face 数据在 CPU 上只训练输出头的快速路径，`models/heads/vision_heads.pt` 就是第 4 节训练出来的、App 实际使用的版本。

```
pip install -r requirements.txt
python -m unittest discover -s tests      # 不需要 torch 的单元测试
```

## 1. 全场景视觉识别模型（替换 0.12 的关键词匹配）

类别与 `LumaCore/SceneTaxonomy.swift` 中的 `SceneKind` **完全一致**（测试会检查）：
`portrait group food architecture street nightCity mountain coast lakeReflection forest snow sunset sky flower pet indoor document general`。

数据建议：
1. **公开场景数据**：Places365，经 `taxonomy.PLACES365_MAP` 映射，每类上限 6000 张，权重 0.7；
2. **自有取景器数据（最重要）**：用 App 在真实场景里录制的取景帧，按 `inhouse/<scene>/xxx.jpg` 存放，权重 1.5。混合场景可以用旁挂 JSON 给软标签，例如 `{"labels": {"portrait": 0.7, "coast": 0.3}, "group": "trip_12"}`；
3. **困难样本**：优先补 0.12 混淆过的组合（`taxonomy.CONFUSABLE_PAIRS`），例如摩天楼与天空、室内绿植与花草、风景中的小人与人像。

```
python -m scene.prepare_manifest --places-list places365_train_standard.txt \
    --places-categories categories_places365.txt --places-prefix places365/ \
    --custom-root inhouse/ --out data/scene.jsonl
python -m scene.train_scene --manifest data/scene.jsonl --root data/ --epochs 30 --out runs/scene
python -m scene.export_scene --checkpoint runs/scene/best.pt --out LumaScene.mlpackage
```

训练时使用模拟取景器的增强（曝光和白平衡漂移、噪声、轻微模糊、倾斜、宽松裁切）。按宏平均召回率选模型，并输出易混淆组合的混淆率，建议上线门槛：宏平均召回率 ≥ 0.85，每个易混淆组合 ≤ 5%。

## 2. 审美模型（专业作品加人工偏好）

一个骨干网络带两个输出头，联合训练：
- **评分分布头**：10 档评分分布，EMD 损失。数据来自专业或策展评分：有授权的专业摄影作品集加专家评审打分，研究阶段也可以用 AVA、AADB、PARA 等公开集（注意它们的许可多为非商用）；
- **偏好头**：Bradley–Terry 损失，学习“同一场景两张里人更喜欢哪张”。数据来自标注工具里的二选一，或用户同意后的 App 内行为（例如连拍时保留了哪张）。按标注一致性加权，与多数意见长期不一致的标注员票数减半。

```
python -m aesthetic.prepare_pairs --raw data/judgements.jsonl --out data/pairs.jsonl
python -m aesthetic.train_aesthetic --ratings data/ratings.jsonl --pairs data/pairs.jsonl \
    --root data/ --out runs/aesthetic
python -m aesthetic.export_aesthetic --checkpoint runs/aesthetic/best.pt --out LumaAesthetic.mlpackage
```

评估指标：评分的 Kendall τ，偏好对准确率（同组、未参与训练的配对）。训练时不做随机裁切，因为裁切会改变构图，而构图正是要打分的对象。

## 3. 快速路径：Hugging Face 数据加 CPU 训练（`hf/`）

不需要 GPU：冻结预训练骨干网络，只训练输出头，在 4 核 CPU 上几十分钟就能跑完。效果不如第 1、2 节的完整微调，但能马上得到可用的 Core ML 模型。本节是第一版（独立的 LumaScene、LumaAesthetic 两个模型），已被第 4 节的 LumaVision 取代；这里的场景、审美数据第 4 节继续使用。

| 用途 | Hugging Face 数据集 | 用量 |
| --- | --- | --- |
| 场景（风光、城市、室内等） | `ljnlonoljpiljm/places365-256px` | 只按 `taxonomy.PLACES365_MAP` 读取对应类别的行组，每类 600 张；城市类中偏暗的画面标为 nightCity |
| 美食 | `ethz/food101` | 1 个分片 |
| 宠物 | `cvdl/oxford-pets` | 1 个分片 |
| 人像 / 合影 | `detection-datasets/coco` | 按人体框判定：1–2 人且最大框占画面 ≥ 12% 为人像；≥ 3 人且合计 ≥ 15% 为合影 |
| 文档 | `hadasBublil/rvl_cdip-small-200` | 6 类扫描文档 |
| 审美 | `trojblue/AVA-aesthetics-10pct-min50-10bins` | AVA 的 10% 子集，每张图 ≥ 50 票，带 10 档票数分布 |

```
python -m hf.download_hf --out /data/luma-hf                    # 约 7 GB
python -m hf.build_features scene     --data /data/luma-hf --out feats/scene.npz
python -m hf.build_features aesthetic --data /data/luma-hf --out feats/aesthetic.npz
python -m hf.train_heads scene     --feats feats/scene.npz     --out runs/scene_head
python -m hf.train_heads aesthetic --feats feats/aesthetic.npz --out runs/aesthetic_head --ava /data/luma-hf/ava
python -m hf.export_models scene     --head runs/scene_head/head.pt     --out models/LumaScene.mlpackage
python -m hf.export_models aesthetic --head runs/aesthetic_head/head.pt --out models/LumaAesthetic.mlpackage
python -m hf.coreml_check reference --scene-head runs/scene_head/head.pt \
    --aesthetic-head runs/aesthetic_head/head.pt --out models/reference.json
```

- 骨干网络：场景用 `convnext_nano.in12k_ft_in1k`（适合取景时实时运行）；审美用 `vit_base_patch32_clip_224.openai`（CLIP 特征对审美判断效果好，只在拍摄后运行）。
- “人工偏好”的来源是 AVA 的票数：对每一对图片，用两张图的均分差除以标准误，得到“众人更喜欢 A”的概率，作为 Bradley–Terry 的软标签；票数分不出高下的图片对权重很小。没有用 AI 生成图的偏好数据集，因为它们不是照片。
- 第一版 **sunset（日落）没有训练数据**；第 4 节用 TAD66K 的 sunset 主题补上了。
- 导出时会核对：导出模型与训练时的计算路径输出一致；macOS CI 会运行 Core ML 预测，与 PyTorch 参考输出比对（`hf/coreml_check.py`）。
- 量化：默认场景用 8 位线性量化（14 MB），审美用 8 位调色板（84 MB）。CI 比较过 6 位：审美分偏差达 0.5，场景结果出现翻转，所以没有采用。
- 测试结果：场景模型测试集宏平均召回率 0.775（Places365 等数据，sunset 无数据）；审美模型 AVA 验证集 SRCC 0.648、PLCC 0.659，众人能分出高下的图片对判断正确率 0.82。
- 许可：Places365、AVA、Food-101、COCO、RVL-CDIP 都是研究用途数据集，商用前必须换成有授权的数据重新训练。

## 4. LumaVision 与 LumaDepth：六个模型加取景模型（当前版本）

场景、审美、构图、光线、人像五个模型共用一个冻结的 CLIP ViT-B/32（`vit_base_patch32_clip_224.openai`，整幅画面等比缩放加黑边到 224），每个模型是一个小输出头（LayerNorm → 768→256 → GELU → Dropout → 输出），导出成一个 Core ML 模型 `LumaVision`：取景器里一次推理就得到全部结果。深度单独用预训练的 Depth Anything V2 Small（`LumaDepth`）：在 CPU 上重新训练只会更差，所以没有训练。

| 模型 | 数据（Hugging Face） | 标签 | 测试集结果 |
| --- | --- | --- | --- |
| 场景（18 类） | 第 3 节的场景数据 + `Shuai1995/TAD66K…` 的 sunset 主题 | `SceneKind` | 宏平均召回率 0.803，准确率 0.840；日落 1.00、宠物 1.00、文档 1.00、夜景城市 0.42、湖泊倒影 0.65 |
| 审美 | 完整 AVA（`trojblue/AVA-Huggingface`，255,502 张，每张 ≥ 50 票，DPChallenge 摄影社区评分）；TAD66K 全部 47 个主题（66,327 张） | 评分分布 + 由票数推出的偏好对；TAD66K 审美分作辅助任务 | 见下方 LumaJudge：AVA 测试集（28,132 张）SRCC 0.689（旧模型在同一批照片上 0.644）；单个新主干的偏好对正确率 0.83（旧 0.81） |
| 构图 | `Iceclear/AADB`（10k 张，11 个属性 + 总分）；`chitradrishti/GAIC`（每张图最多 24 个打分裁切，共 29,664 个） | AADB 三分法、平衡、对称、重复、主体、景深等；GAIC 裁切分，训练时加同图内的成对排序损失 | AADB 总分 SRCC 0.666，主体 0.68，景深 0.44，三分法 0.22；GAIC 同图排序 SRCC 0.45，预测最佳裁切在真实前 5 的比例 0.48，所选裁切分数为最佳的 78% |
| 取景（构图大模型） | `chitradrishti/CPCDataset`（10,797 张，每张 24 个取景 × 6 人比较）、GAIC（1,236 张）、`davanstrien/CropAdvisor-FCDB`（1,493 张专家裁切）、`chitradrishti/cuhk-cropping`（950 张，3 位摄影师）；共 14,476 张照片、172,523 个取景 | 取景分：同一场景的不同取景由人排序；缩放：当前取景到人选取景的线性比例的对数（+ 为该推近）；要更广 / 更紧（≥ 1.25 倍）的概率 | 取景分同图排序 SRCC：GAIC 0.627（旧构图头 0.458），CPC 0.607（旧 0.41），预测最佳取景落在真实前 3 的比例 CPC 0.85、GAIC 0.67；缩放 SRCC 0.626，需要调整时方向正确 88%；“要更广”精确率 0.66、召回率 0.70（阈值 0.6 时精确率约 0.70）；“要更紧”很少有把握（召回率接近 0） |
| 光线 | `chaofengc/IQA-PyTorch-Datasets` 的 SPAQ（11,125 张手机照片）、`xyliu6/koniq10k-1024x768`（10,073 张）；TAD66K 的夜景、日落、阳光、阴天、灯光、日间主题 | SPAQ 质量、亮度、色彩、对比、噪点、清晰度；KonIQ 质量；6 种光线条件 | SPAQ 质量 SRCC 0.879（亮度 0.78、噪点 0.79、清晰度 0.87）；KonIQ SRCC 0.824、PLCC 0.841；光线条件准确率 0.889（阳光 0.68 最低） |
| 人像 | TAD66K 的 portrait、people、family 主题（16,604 张，带主题内审美分）；`MichalMlodawski/closed-open-eyes`（12,000 张 AI 生成人脸，ODC-BY） | 人像审美分；睁眼/闭眼（裁出眼部，模拟 App 的人脸框） | 人像 SRCC 0.558；睁眼在合成测试集上 1.00（真实照片会更难） |
| 深度 | `depth-anything/Depth-Anything-V2-Small-hf`（Apache-2.0） | — | 未训练；导出时把位置编码固定为 518×392，与 PyTorch 原模型最大差 2.4e-7 |

```
python -m hf.download_vision --out /data/luma             # AADB、GAIC、TAD66K（只取需要的主题）、KonIQ、SPAQ（边下边缩到 768 px）、睁眼、深度权重
# --data 同时放第 3 节 download_hf 的数据（场景用）；feats/ 里还要有第 3 节的 aesthetic.npz
for s in scene aadb gaic koniq spaq tad eyes; do python -m hf.vision_feats $s --data /data/luma --out /data/luma/feats/clip_$s.npz; done
python -m hf.train_vision --feats /data/luma/feats --out runs/vision --aesthetic runs/aesthetic_head/head.pt
for s in cpc gaic fcdb cuhk; do python -m hf.framing_feats --data /data/luma --out /data/luma/feats --source $s; done
for s in ava tadall aadb koniq spaq scene eyes; do python -m hf.judge_feats $s --data /data/luma --out /data/luma/judge; done
python -m hf.train_judge --judge /data/luma/judge --out runs/judge
python -m hf.train_judge --judge /data/luma/judge --out runs/judge_aes --sources ava tadall --width 384 --layers 3
python -m hf.train_judge --judge /data/luma/judge --out runs/judge2 --width 320 --corr 1 --ema 0.999 --seed 1
python -m hf.train_judge --judge /data/luma/judge --out runs/judge_aes2 --sources ava tadall --width 384 --layers 3 \
    --corr 1 --ema 0.999 --seed 1
python -m hf.blend_judge --judge /data/luma/judge --models runs/judge/judge_head.pt runs/judge_aes/judge_head.pt \
    runs/judge2/judge_head.pt runs/judge_aes2/judge_head.pt --out runs/judge_blend.json
python -m hf.train_framing --feats /data/luma/feats --out runs/framing --ablation
python -m hf.export_vision --heads runs/vision/vision_heads.pt --framing runs/framing/framing_head.pt --view-as-crop \
    --judge runs/judge/judge_head.pt runs/judge_aes/judge_head.pt runs/judge2/judge_head.pt \
    runs/judge_aes2/judge_head.pt --blend runs/judge_blend.json --out models/LumaVision.mlpackage --compress pal8
python -m hf.export_depth --out models/LumaDepth.mlpackage --compress int8
python -m hf.coreml_check reference --vision-heads runs/vision/vision_heads.pt \
    --framing runs/framing/framing_head.pt --view-as-crop \
    --judge runs/judge/judge_head.pt runs/judge_aes/judge_head.pt runs/judge2/judge_head.pt \
    runs/judge_aes2/judge_head.pt --blend runs/judge_blend.json --depth depth-anything/Depth-Anything-V2-Small-hf --out models/reference.json
```

- 训练集、验证集、测试集：AADB、GAIC、KonIQ、TAD66K 用官方划分（GAIC 训练集再按图片哈希分出 12% 做验证）；SPAQ 的 ratio802 划分只有训练、验证两部分，验证部分（20%）当测试集用，训练集再留 10% 做验证；其余按 key 哈希划分。每个输出头在验证集上选最好的一轮，最后只在测试集上评一次。完整结果在 `models/LumaVision.metrics.json`。
- 回归目标按训练集标准化（标准分），所以各输出头可以直接加权融合；融合公式见 `LumaApple/LumaModelRunners.swift` 的 `fusedZ`。
- 4 核 CPU 上：提取特征约 2 小时（12 万多张图），训练全部输出头约 1.5 分钟。
- **LumaJudge：审美模型升级，并和其他模型一起提升**（`hf/judge_feats.py`、`hf/train_judge.py`、`hf/blend_judge.py`）：
  - 特征：同一次骨干推理里多取一些信息，每张图 20 个 token：最后的类别 token、3×3 位置格子，以及第 4、6、8、10、12 层的类别 token 和图块均值（浅层保留清晰度、噪点、色彩、质感这些审美要用、但最后一层已经抽象掉的信息）。手机上骨干推理不变，只多了几个很小的头。在 AVA 子集上先做了线性对照：只用类别 token SRCC 0.648，加上各层 token 0.685。
  - 数据：AVA 从 10% 子集换成完整的 255,502 张（逐个分片流式下载、提特征后删除，不占磁盘），TAD66K 从 16,604 张换成全部 66,327 张；AADB、KonIQ、SPAQ、场景、睁眼数据沿用。每个 token 位置先用 PCA 从 768 维降到 384 维（保留 89–99.6% 方差），全部特征才能放进内存；导出时 PCA 是模型里一层固定的线性变换。
  - 模型：一个所有输出头共用的主干（2 层、256 宽的小 Transformer，读 20 个 token），各数据集只对自己有标签的输出头算损失，按数据量的平方根混合采样，小数据集不会被 AVA 淹没；另训练一个只看审美数据（AVA + TAD66K）的更大主干（3 层、384 宽）。
  - 融合：每个输出头在验证集上从“旧头、共用主干、审美主干”的加权组合里选最好的（权重步长 0.25），只在测试集上评一次。结果每个头都比旧模型好：审美 AVA SRCC 0.644 → 0.683；场景宏平均召回 0.792 → 0.812；KonIQ 0.824 → 0.838；SPAQ（6 项平均）0.812 → 0.826；人像 0.558 → 0.573；光线条件 0.918 → 0.929；AADB（12 项平均）0.408 → 0.417。单独的共用主干只在审美、SPAQ 上更好，场景、人像、AADB 略差，所以按头融合而不是直接替换。
  - 第二轮（继续训练）：再训练两个主干，加入权重的指数滑动平均（EMA 0.999）和直接针对排序的批内相关性损失，换随机种子，各自停在验证集最好的一轮（之后开始过拟合）。五个候选（旧头 + 两轮各两个主干）重新按头融合，测试集上和第一轮相比：审美 AVA 0.683 → 0.689（最初 0.644）；人像 0.573 → 0.591；KonIQ 0.838 → 0.846；SPAQ 0.826 → 0.837；AADB 0.417 → 0.420；场景（0.812）和光线条件（0.929）持平。只保留第二轮两个主干会让场景、AADB、光线退回第一轮以下，所以四个主干都保留：LumaVision 再大约 23 MB，推理耗时基本不变（PyTorch CPU 约 53 ms）。
  - 成本：4 核 CPU 上提特征约 3.5 小时（AVA 2.5 小时），共用主干训练约 40 分钟，审美主干约 85 分钟；LumaVision 增大约 16 MB（87 → 103 MB）；单次推理在 PyTorch CPU 上 41 → 53 ms（约 +30%），CI 模拟器里取景推理约 160 → 390 ms（模拟器走 CPU，机器之间也有波动）。取景调度按实测耗时自动拉长间隔，不会卡住取景；真机上的耗时还需要实测。结果在 `models/LumaJudge.metrics.json`，权重在 `models/heads/` 下的 `judge_head.pt`、`judge_aes_head.pt`、`judge2_head.pt`、`judge_aes2_head.pt` 和 `judge_blend.json`。
  - 没用上的：PARA（31k 张、带构图/色彩/光线等分项评分）的压缩包有密码，要签许可协议才能拿到，所以没有使用。
- **取景模型怎么训练**（`hf/framing_feats.py`、`hf/train_framing.py`）：每张照片取整幅、人工标注的取景和若干“相机形状”（4:3、3:2、16:9、1:1）的合成取景（从人选取景的一半到 2.5 倍），每个取景单独过冻结骨干，保留类别 token 和 7×7 图块 token 平均成的 3×3 格子（模型能看到东西在画面哪里，这是旧构图头没有的）。上面是一个 2 层、256 宽的小 Transformer，四个输出：取景分（同图成对排序损失）、缩放（Huber 回归）、更广/保持/更紧三分类，外加不导出的“人选取景中心在哪”辅助目标。取景太小时不放大（长边至少 200 像素），以免模型靠模糊程度判断缩放。整幅照片的权重 ×3，因为相机画面最像整幅照片，而它们只占取景的 1/12：不加权时模型对整幅照片偏向“该拉远”，加权后“要更广”在整幅照片上只触发 3.5%。只用类别 token 的对照版本（第一轮设置）：缩放一样好（0.624），取景分差不少（GAIC 0.537），所以图块格子主要帮了取景排序。导出时取景分替换 `composition[0]`（拍后裁切选择用它），四个值另作 `framing` 输出给镜头选择用。4 核 CPU 上提取特征约 70 分钟，训练约 12 分钟。指标在 `models/LumaFraming.metrics.json`。
- **局限**：骨干网络冻结；取景数据来自已经拍好的照片，标注只能表达“在这张照片里怎么裁”，所以模型几乎学不到“比整张照片更紧很多”（长焦那种推近），“要更紧”的判断很弱，长焦主要还是靠 App 自己的推近；真实相机画面（尤其超广角的畸变边缘）和这些照片有差距，没有在真机上验证；人像审美分来自 TAD66K 众包评分，不是专业摄影师；睁眼数据是合成人脸。要接近专业水平，需要有授权的专业作品集、专家评分和 App 内的真实选择，在 GPU 上做完整微调。
- 许可：AADB、GAIC、TAD66K、SPAQ、CPC、FCDB 和 CUHK/MSR 裁切数据集是研究数据集（MSR 许可禁止再分发和商用）；KonIQ-10k 为 CC BY 4.0；closed-open-eyes 为 ODC-BY；Depth Anything V2 Small 为 Apache-2.0。商用前要逐一核对，换成有授权的数据重新训练。

## 5. LumaMotion：运动预测（跟拍用）

跟拍要知道主体“接下来会去哪”，才能提前给它留出空间、提前提示转手机。`hf/motion_data.py` 从两个跟踪数据集里只读出标注框（不下载图片，用 HTTP 范围请求从远程压缩包里取 groundtruth 和每段视频的第一帧来得到画面尺寸）：

- `l-lt/LaSOT`：1,400 段视频、70 类物体（人、动物、车辆、球类……），每帧一个目标框，30 fps，共 351 万帧，带遮挡和出画标记；官方训练 / 测试划分。
- `noahcao/dancetrack`：舞者（快速、多变、相互穿插），683 条轨迹、64 万帧。
- `jinyoungkim/GoT-10k`（第二轮加入）：9,515 段视频、142 万帧，见下文。

`hf/train_motion.py`：输入是主体过去 1 秒的框（按 15 Hz 重采样，16 步，都相对最新的框、以主体大小为单位，加上它在画面里的位置和大小），输出 0.2 / 0.4 / 0.6 / 1.0 秒后的位置和大小以及各自的不确定度（高斯负对数似然）。模型是 4 层残差 MLP（约 40 万参数），训练时加了速度缩放（0.75–1.33 倍）、左右翻转和跟踪器抖动，139 万个训练样本，4 核 CPU 上 20 轮约 6 分钟。

测试集（11 万个样本，没参与训练的视频）上，中心位置误差（单位：主体大小）：

| 预测 | 0.2 秒 | 0.4 秒 | 0.6 秒 | 1.0 秒 |
| --- | --- | --- | --- | --- |
| LumaMotion | **0.171** | **0.310** | **0.417** | **0.583** |
| 保持不动 | 0.220 | 0.370 | 0.481 | 0.651 |
| 恒定速度（最近 0.2 秒） | 0.231 | 0.478 | 0.719 | 1.194 |
| 恒定速度（最近 0.4 秒） | 0.238 | 0.460 | 0.669 | 1.081 |

1 秒后的误差比跟踪器常用的“恒定速度”低一半，按画面高度算是 8.7%（恒定速度 17.4%）；舞者 0.27（恒定速度 0.47），LaSOT 0.72（1.53）。模型给的不确定度偏保守（真实位置落在 1σ 椭圆内的比例约 56%，理想值 39%），跟拍时据此决定留多少前方空间。指标在 `models/LumaMotion.metrics.json`，权重 `models/heads/motion.pt`，导出 `python -m hf.train_motion --data . --out models/heads --from-checkpoint --export LumaMotion.mlpackage`。手机上的输入由 `luma_motion_features`（`LumaPolicy.c`）计算，和 Python 版逐项一致（最大差 5×10⁻⁷）。

**第二轮（继续训练，提高预测准确度）**：

- 数据：加入 `jinyoungkim/GoT-10k`（9,335 段训练视频、480 多类物体，10 fps；它的 180 段验证视频的物体类别不在训练集里，作为测试）。官方压缩包是拆成两半的 70 GB zip，按一个连续文件做范围读取，只取标注。训练样本从 139 万增加到 295 万。
- 试了几个方向，所有模型都在同一批测试锚点上和第一版比：
  - 只加数据（模型不变）：1 秒误差 0.5645 → 0.5625，几乎没变。
  - 多模态（同时预测 4 种可能的走法及其概率）、更大的网络、更长的历史（1.6 秒）：选“最可能的那一种”反而略差（0.580），概率加权平均好一点（0.553）；历史从 1.07 秒加到 1.6 秒没有帮助（0.556 对 0.553），所以 App 继续用 1 秒历史，不用改。如果每次都能挑中对的那种走法误差会降到 0.41，说明剩下的误差主要来自“未来本身不确定”。
  - 直接按评测的距离误差训练预测点（不确定度仍用似然单独学）：最有效，0.2 秒误差降 6%。
- 最终模型：验证集上选出的 3 个模型的集成（多模态的 C，加上按距离误差训练、不同随机种子的 D、D2），只在测试集上评一次：

| 预测（误差单位：主体大小） | 0.2 秒 | 0.4 秒 | 0.6 秒 | 1.0 秒 |
| --- | --- | --- | --- | --- |
| 第一版 LumaMotion | 0.165 | 0.299 | 0.403 | 0.565 |
| **第二版（集成）** | **0.153** | **0.284** | **0.389** | **0.550** |
| 保持不动 | 0.212 | 0.357 | 0.464 | 0.629 |
| 恒定速度（最近 0.2 秒） | 0.222 | 0.459 | 0.691 | 1.149 |

  三个测试来源都变好：LaSOT 1 秒 0.711 → 0.691，GOT-10k（训练中没见过的物体类别）0.362 → 0.350，舞者 0.273 → 0.271。提升是实打实的但不大（0.2 秒 7%，1 秒 2.6%）：只看框的轨迹，能预测的部分已经接近上限，要再明显提高需要画面内容（人朝哪边、球往哪飞）或手机陀螺仪。模型 15 MB（三个成员），每帧推理仍在 1 毫秒量级。训练：`hf/train_motion.py`（`--modes`、`--point`、`--hist`、`--compare`）和 `hf/ensemble_motion.py`；指标和每次试验的配置在 `models/LumaMotion.metrics.json`。

用在跟拍里时发现：模型对平滑运动的预测会向“停下来”收缩（真实数据里很多物体会突然停下或原地晃动，收缩能降低平均误差），在模拟器自检的匀速移动目标上只预测出约一半的位移。所以跟拍的“跟上主体”用跟踪框实测的速度，模型只负责决定前方留多少空间。

局限：输入只有框的轨迹，没有画面内容（看不到人朝哪边、球往哪飞）和手机自身的运动（陀螺仪）；数据里的镜头大多是固定或跟拍的视频，和手持取景不完全一样。许可：LaSOT、DanceTrack 都是研究数据集。

## 数据格式

见 `luma_train/data.py` 文件头注释（场景、评分、偏好三种 JSONL）。训练、验证、测试按“组”（连拍或同一场景 id）哈希划分，避免近似重复的图片泄漏到验证集。

## 隐私

App 内采集的取景帧和偏好信号只能在用户明确同意后上传，并应去除位置信息；训练数据集需要记录来源与许可。
