# Data-Sythesis仓库文件说明

这个仓库是在 Meta SAM3 代码基础上整理出来的本地实验工程。里面既有官方 SAM3 的模型、训练、评估、示例代码，也有一些个人写的图像分割、背景编辑、前景合成和耗时统计脚本。

整体可以理解成三层：

1. `sam3/`：SAM3 核心 Python 包，负责模型构建、图像/视频推理、训练和评估。
2. `examples/`、`scripts/`、`assets/`：官方示例、评估脚本和演示素材。
3. 根目录下的 `main.py`、`main_mt.py`、`detect.py`、`Background_Editing.py`、`merge.py`、`revise.py`、`inference_time.py`：后续针对番茄图像、背景编辑、图像合成等任务写的实验脚本。

## 快速开始

建议先创建虚拟环境，再安装当前包：

```bash
pip install -e .
```

如果要运行 notebook 示例，可以额外安装：

```bash
pip install -e ".[notebooks]"
```

如果要跑训练或评估相关代码，可以按需安装：

```bash
pip install -e ".[train,dev]"
```

模型权重默认从根目录的 `sam3.pt` 读取。这个文件很大，是 SAM3 推理/构建模型时默认使用的 checkpoint。

## 根目录文件

| 文件 | 作用 |
| --- | --- |
| `pyproject.toml` | Python 包配置，定义项目名、依赖、可选依赖、格式化和测试配置。 |
| `sam3.pt` | SAM3 模型权重文件，`sam3/model_builder.py` 默认会加载它。 |
| `main.py` | 单张图片分割实验脚本：用文本 prompt 检测目标，生成合并 mask、前景图、背景去除图和检查用 overlay。当前图片路径写死在脚本里。 |
| `main_mt.py` | 批量版前景/背景生成脚本：遍历输入文件夹，使用 SAM3 按 `tomato` prompt 抠图，输出透明前景 PNG 和目标区域变白的背景图。 |
| `detect.py` | 检测框可视化脚本：加载单张图片，用文本 prompt 推理，手动画检测框和标签，并保存结果图。 |
| `Background_Editing.py` | 基于 mask 调整背景亮度和对比度的脚本。会读取原图和 mask，输出亮度版、对比度版、亮度+对比度版。 |
| `merge.py` | 前景和背景合成实验脚本。包含直接 alpha paste 和 OpenCV `seamlessClone` 两种融合方式。 |
| `revise.py` | 图片尺寸修正脚本，主要用于把图片 resize 到 FLUX 更容易接受的尺寸，例如 `1024x1024`。 |
| `inference_time.py` | 比较完整的流水线脚本：SAM3 抠前景、生成背景变体、前景背景合成，并统计各步骤耗时。 |
| `backup` | 一个无扩展名的备份文件，可能是临时保存的旧代码或笔记。 |
| `LICENSE` | 项目许可证。 |
| `CODE_OF_CONDUCT.md` | 行为准则文档。 |
| `CONTRIBUTING.md` | 贡献说明文档。 |
| `MANIFEST.in` | Python 打包时需要包含的额外文件配置。 |

注意：根目录这些个人脚本里有不少绝对路径，例如 `D:\PROJECT\sam3\FG`、`C:\Users\19311\Desktop\...`。换机器或换数据集运行前，需要先把脚本顶部或 `main()` 里的路径改成自己的输入/输出目录。

## 主要目录

### `sam3/`

SAM3 的核心源码目录。

| 子目录/文件 | 作用 |
| --- | --- |
| `sam3/__init__.py` | 暴露 `build_sam3_image_model`，并定义版本号。 |
| `sam3/model_builder.py` | 模型构建入口。包含图像模型、视频模型、tracker、checkpoint 加载和 Hugging Face 下载逻辑。 |
| `sam3/model/` | SAM3 图像/视频模型主体代码，包括 encoder、decoder、text encoder、tokenizer、mask head、tracking predictor、video inference 等。 |
| `sam3/sam/` | SAM/SAM2 风格的底层模块，如 prompt encoder、mask decoder、transformer、RoPE 等。 |
| `sam3/agent/` | 基于 SAM3 的 agent 相关代码，包括 LLM client、SAM3 client、可视化和辅助几何工具。 |
| `sam3/eval/` | 评估相关代码，包括 COCO、CGF1、YTVIS、SACO VEval、HOTA/TETA 工具等。 |
| `sam3/train/` | 训练相关代码，包括 dataset、transform、loss、matcher、optimizer、trainer、训练配置等。 |
| `sam3/perflib/` | 性能相关工具，如 NMS、connected components、Triton 实现和测试。 |
| `sam3/visualization_utils.py` | 推理结果可视化工具。 |
| `sam3/logger.py` | 日志工具。 |

常用入口：

```python
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

model = build_sam3_image_model()
processor = Sam3Processor(model)
```

### `examples/`

Jupyter Notebook 示例，适合学习官方用法。

| 文件 | 作用 |
| --- | --- |
| `sam3_image_predictor_example.ipynb` | 单图推理示例。 |
| `sam3_image_batched_inference.ipynb` | 批量图像推理示例。 |
| `sam3_image_interactive.ipynb` | 交互式图像分割示例。 |
| `sam3_video_predictor_example.ipynb` | 视频预测/跟踪示例。 |
| `sam3_for_sam1_task_example.ipynb` | SAM1 类任务示例。 |
| `sam3_for_sam2_video_task_example.ipynb` | SAM2 视频任务示例。 |
| `sam3_agent.ipynb` | SAM3 agent 示例。 |
| `saco_*_example.ipynb` | SACO gold/silver/veval 相关评估和可视化示例。 |

### `scripts/`

离线评估、数据处理和结果提取脚本。

| 路径 | 作用 |
| --- | --- |
| `scripts/extract_odinw_results.py` | 提取 ODINW 评估结果。 |
| `scripts/extract_roboflow_vl100_results.py` | 提取 Roboflow VL100 评估结果。 |
| `scripts/eval/standalone_cgf1.py` | 独立运行 CGF1 指标的脚本。 |
| `scripts/eval/gold/` | gold image eval 相关脚本和说明。 |
| `scripts/eval/silver/` | silver image eval 数据下载、预处理、抽帧和说明。 |
| `scripts/eval/veval/` | SACO video eval 数据下载、标注更新、帧准备和说明。 |

这些目录下面各自还有更详细的 `README.md`，跑官方评估时优先看对应子目录文档。

### `assets/`

演示素材和 tokenizer 资源。

| 路径 | 作用 |
| --- | --- |
| `assets/bpe_simple_vocab_16e6.txt.gz` | 文本 tokenizer 的 BPE 词表，模型构建时会用到。 |
| `assets/images/` | 示例图片，例如 `truck.jpg`、`test_image.jpg`、`groceries.jpg` 等。 |
| `assets/videos/` | 示例视频和视频帧。 |
| `assets/veval/` | VEval toy ground truth / prediction / result 示例数据。 |
| `assets/model_diagram.png` | 模型结构图。 |
| `assets/*.gif`、`assets/*.jpg`、`assets/*.png` | 官方演示图、动图和数据集示意图。 |

## 个人实验脚本关系

当前根目录脚本可以串成下面这个流程：

1. `detect.py`：先验证 SAM3 能否根据文本 prompt 找到目标。
2. `main.py` / `main_mt.py`：用 SAM3 生成目标 mask、透明前景、目标移除后的背景。
3. `Background_Editing.py`：根据 mask 对背景区域做亮度/对比度调整。
4. `merge.py`：把前景贴回背景，比较直接融合和 seamless clone。
5. `inference_time.py`：把前景提取、背景变体、合成、耗时统计整合到一个流水线里。
6. `revise.py`：在需要接入 FLUX 或其他生成模型前，统一图片尺寸。

## 运行注意事项

- 默认 checkpoint 路径是 `sam3.pt`。如果文件不存在，可以在调用 `build_sam3_image_model(checkpoint_path=...)` 时传入其他路径，或者使用 Hugging Face 下载逻辑。
- 多数推理脚本默认优先使用 CUDA；没有 GPU 时会退到 CPU，但速度会慢很多。
- 个人脚本里的路径大多是硬编码的，运行前要先改输入目录、输出目录和 prompt。
- `main.py`、`main_mt.py`、`detect.py` 等脚本里的 prompt 当前偏向番茄目标，例如 `tomato`、`ripe green cherry tomato`，换任务时要同步修改。
- 如果终端显示中文注释乱码，通常是文件编码或 PowerShell 编码问题，不一定影响 Python 运行。


