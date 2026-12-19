# ImageDataBuilder

面向无人机目标检测的数据采集工具。它按内置查询矩阵搜索图片，下载后校验文件签名、按 SHA-256 去重、支持断点续跑，并把来源与查询信息写入 JSONL 清单，便于后续过滤、清洗和标注。

## 数据分组

- `target`: 飞行中的多旋翼、固定翼、FPV、军用和民用无人机，以及不同天空背景和距离下的无人机。
- `similar`: 外形或场景与无人机接近的对象，例如遥控飞机、飞行汽车、无人机风筝和飞行机器人概念图。
- `distractor`: 鸟、风筝、远处直升机、气球、天空杂物等易混淆负样本。
- `vendor`: 大疆、影石、Autel、Parrot、Skydio、HoverAir、Flyability、Wingtra、Freefly 和 Yuneec 官网产品图。

默认查询矩阵包含 68 个中英文查询。每个查询默认最多取 30 张候选图，完整运行会产生大量原始数据。建议先按分组、查询数量或图片数量小批量运行，完成人工过滤后再定向补量。

图片来源默认使用 Bing 和搜狗图片。`--source all` 还会尝试 Google 与 Wikimedia Commons；这些站点是否可用取决于当前网络、地区限制和站点限流。Google 在当前部分网络会直接断开，因此不在默认来源中。

## 安装

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

视频抽帧还需要系统可执行的 `ffmpeg`，例如 Ubuntu 上执行 `sudo apt install ffmpeg`。

## 使用

```bash
# 查看全部查询
python main.py queries

# 先只抓无人机主目标，20 个查询，每查询最多 20 张
python main.py crawl --group target --limit-queries 20 --max-per-query 20

# 抓取全部目标组，但本次最多成功保存 1000 张
python main.py crawl --source all --workers 4 --max-images 1000

# 只补“远距离”相关查询
python main.py crawl --query 远距离

# 只使用 Wikimedia Commons，便于保留许可与作者元数据
python main.py crawl --source wikimedia --group target

# 同时使用 Bing、搜狗、Google 和 Wikimedia
python main.py crawl --source all --group target --max-images 500

# 导出便于表格筛选的 CSV
python main.py export --manifest data/manifest.jsonl --output data/dataset.csv

# 依据标题、描述和页面 URL 中的关键词去掉一部分明显噪声
python main.py export --manifest data/manifest.jsonl --output data/dataset_prefiltered.csv --relevance-prefilter

# 下载带 YOLO 标注的公开无人机检测数据集
python main.py public --output data/public_drone_yolo

# 搜索 Bilibili 视频，截取片段并每 2 秒抽取一帧
python main.py video --query '无人机 飞行' --query 'FPV 穿越机' --max-videos 10 --start-seconds 5 --clip-seconds 30 --frame-interval 2

# 从指定视频 URL 抽帧
python main.py video --url 'https://www.bilibili.com/video/BV1TxfYBDECZ' --clip-seconds 20 --frame-interval 1

# 采集大疆和影石官网
python main.py vendor --vendor dji --vendor insta360 --max-pages 20 --max-per-vendor 250

# 采集全部内置厂商官网
python main.py vendor --vendor all --max-images 1500
```

文件夹名称带有查询哈希，同一个查询重复运行不受目录名冲突影响。`manifest.jsonl` 只追加成功保存的图片记录，`failures.jsonl` 记录搜索和下载失败项。再次运行相同任务时会根据来源 URL 和清单跳过已经处理过的候选图。

## 产物

```text
data/
├── images/
│   ├── target/
│   │   └── drone-in-flight-photo-xxxxxxxx/
│   │       └── <sha256>.jpg
│   ├── similar/
│   └── distractor/
├── manifest.jsonl
├── failures.jsonl
├── summary.json
└── dataset.csv            # 运行 export 后生成
```

`manifest.jsonl` 每行一张图片，主要字段包括：

- `provider`, `query`, `group`：来源和检索语义。
- `title`, `description`, `page_url`：网页上下文，可用于后续二次筛选。
- `image_url`, `package_path`, `sha256`, `bytes`：原图地址和本地文件信息。
- `license`, `creator`：Wikimedia 来源可用时记录许可与作者。
- `captured_at`：UTC 抓取时间。

`--max-images` 限制本次成功保存的唯一图片数。搜索结果的原始候选会先去重，但不同 URL 可能指向相同内容，最终仍以 SHA-256 做内容去重。

`--relevance-prefilter` 只根据元数据做轻量筛选，不会删除原始图片和原始清单。元数据为空或语义不直接的图片会因此被排除，所以如需最大召回，请保留未过滤的 `dataset.csv`。

视频抽帧结果使用独立目录和清单：

```text
data/video_frames/
├── images/target/<video-id>/
│   ├── 000000.jpg
│   └── 000001.jpg
├── manifest.jsonl
├── failures.jsonl
└── summary.json
```

视频清单额外包含 `video_url` 和 `timestamp_seconds`。同一个视频成功处理后，再次运行会跳过，避免重复抽帧。

## 厂商官网

`vendor` 模式会访问厂商的产品页、规格页和页面中发现的相关产品链接，提取图片标签、`srcset`、`og:image` 及页面脚本中出现的高清 CDN 资源。官网图片按厂商写入清单，`provider` 字段记录厂商名称。

```text
data/vendor_seed/
├── images/target/vendor-DJI/
├── images/target/vendor-Insta360/
├── manifest.jsonl
├── failures.jsonl
└── summary.json
```

## 公开数据集

`python main.py public` 默认下载 Kaggle 上的 `muki2003/yolo-drone-detection-dataset`。该数据集包含 1359 张图片及 YOLO 格式的无人机标注，适合作为高精度种子集，再与爬虫得到的高召回原始池混合，最后通过模型或人工清理语义噪声。

## VLM 图像过滤

先用 llama.cpp 加载支持视觉的多模态 GGUF 模型，例如 Qwen3-VL，并启动 OpenAI 兼容的
`llama-server`。然后按所有数据目录中的 `manifest.jsonl` 去重并过滤图片：

```bash
python main.py filter --data-dir data --output data/vlm_filtered --workers 4
```

项目根目录的 `run_vlm_filter.sh` 封装了这次实际使用的 Qwen3-VL-8B 启动参数和过滤命令：

```bash
./run_vlm_filter.sh
./run_vlm_filter.sh --limit 20
```

脚本会自动加载 `/data/llm/qwen3-vl-8b` 中的模型，使用 `/code/llama.cpp` 中的 CUDA
运行时；如果检测到同地址已有服务，会直接复用。通过环境变量可覆盖 `MODEL_PATH`、
`MMPROJ_PATH`、`LLAMA_BIN_DIR`、`CUDA_LIB_DIR`、`WORKERS`、`DATA_DIR` 和 `OUTPUT_DIR`。

结果按 `accepted`（可标注无人机正样本）、`review`（需人工复核）、`hard_negative`
（可用的空中易混淆负样本）和 `rejected`（无关或不可标注）分开保存。
`results.csv`、`results.jsonl` 和 `summary.json` 记录每张图的模型分类、可见性、置信度和原因。
重复运行会从已有的 `results.jsonl` 断点续跑，并且按 SHA-256 跨数据集去重。

