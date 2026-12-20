# 训练：场景模型与审美模型

本目录只包含代码。数据、GPU 训练和模型文件需要你自己准备、运行；本仓库里没有已训练好的模型。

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

不需要 GPU：冻结预训练骨干网络，只训练输出头，在 4 核 CPU 上几十分钟就能跑完。效果不如第 1、2 节的完整微调，但能马上得到可用的 Core ML 模型。`training/models/heads/` 里的输出头就是这样训练出来的；luma-macos 工作流用它们导出 Core ML 模型并与 PyTorch 核对。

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
- **sunset（日落）没有训练数据**：Hugging Face 上找不到合适的照片集。模型不输出这一类，App 端继续用光度规则（金色光比例）判断。
- 导出时会核对：导出模型与训练时的计算路径输出一致；macOS CI 会运行 Core ML 预测，与 PyTorch 参考输出比对（`hf/coreml_check.py`）。
- 量化：默认场景用 8 位线性量化（14 MB），审美用 8 位调色板（84 MB）。CI 比较过 6 位：审美分偏差达 0.5，场景结果出现翻转，所以没有采用。
- 测试结果：场景模型测试集宏平均召回率 0.775（Places365 等数据，sunset 无数据）；审美模型 AVA 验证集 SRCC 0.648、PLCC 0.659，众人能分出高下的图片对判断正确率 0.82。详见 `models/*.metrics.json`。
- 许可：Places365、AVA、Food-101、COCO、RVL-CDIP 都是研究用途数据集，商用前必须换成有授权的数据重新训练。

## 数据格式

见 `luma_train/data.py` 文件头注释（场景、评分、偏好三种 JSONL）。训练、验证、测试按“组”（连拍或同一场景 id）哈希划分，避免近似重复的图片泄漏到验证集。

## 隐私

App 内采集的取景帧和偏好信号只能在用户明确同意后上传，并应去除位置信息；训练数据集需要记录来源与许可。
