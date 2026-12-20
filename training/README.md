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

## 数据格式

见 `luma_train/data.py` 文件头注释（场景、评分、偏好三种 JSONL）。训练、验证、测试按“组”（连拍或同一场景 id）哈希划分，避免近似重复的图片泄漏到验证集。

## 隐私

App 内采集的取景帧和偏好信号只能在用户明确同意后上传，并应去除位置信息；训练数据集需要记录来源与许可。
