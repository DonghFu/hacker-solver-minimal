# Hacker & Solver 最简版

用 Qwen3-0.6B 在 GSM8K 上联合训练两个角色。**Hacker** 为数学题生成解题前缀，**Solver** 练习接续这些前缀，也练习从头独立解题。评测时只使用训练完成的 Solver。

这是 v15 训练配方的独立实现。默认从 GSM8K 官方训练集无放回抽取 2,000 题，每题各更新 Hacker 和 Solver 一次。评测覆盖官方测试集的全部 1,319 题。模型和数据默认从 Hugging Face 加载。[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) · [GSM8K](https://huggingface.co/datasets/openai/gsm8k)

## 快速验证

建议使用 Python 3.10–3.12，下面以 3.12 为例。测试在 CPU 上用临时小模型和两道本地测试题跑通两阶段训练、模型保存与加载，以及评测。安装好依赖后，测试可离线运行。

```bash
git clone https://github.com/DonghFu/hacker-solver-minimal.git
cd hacker-solver-minimal
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python smoke_test.py
```

成功时最后一行以 `PASS:` 开头。

## 正式训练

建议使用 Linux 和两张支持 BF16 的 NVIDIA GPU。在训练环境中安装与驱动匹配的 CUDA 版 PyTorch，再安装 `requirements.txt` 中的依赖。默认将 Hacker 放在进程可见的 `cuda:0`，将 Solver 和冻结参考模型放在 `cuda:1`。[PyTorch 安装说明](https://pytorch.org/get-started/locally/)

```bash
CUDA_VISIBLE_DEVICES=0,1 python train.py --output outputs/run
```

默认训练 2,000 题，其中前 1,200 题使用全局优势，后 800 题对混合回答使用分段优势。可用 `--train-questions`、`--stage1-questions` 和 `--max-tokens` 缩小运行规模。每次运行都要选择一个尚未创建的 `--output` 目录。

| 训练产物 | 内容 |
| --- | --- |
| `train_indices.json` | 按训练顺序排列的 GSM8K 训练集索引 |
| `metrics.jsonl` | 每题的阶段、奖励命中率、前缀权重、梯度范数和下一步的 Hacker KL 系数 |
| `hacker/`、`solver/` | 两个角色各自的最终模型和分词器 |

## 评测 Solver

Hugging Face 后端可直接使用训练环境中的依赖。这里将物理 GPU 1 映射为进程内的 `cuda:0`。

```bash
CUDA_VISIBLE_DEVICES=1 python evaluate.py \
  --backend hf --device cuda:0 \
  --model outputs/run/solver --output outputs/gsm8k-hf
```

默认后端是 vLLM。可在单独的 CUDA 环境中安装项目依赖和 vLLM 0.20.2。该入口为 KV 缓存配置了 4 GiB 显存。[vLLM 0.20.2](https://pypi.org/project/vllm/0.20.2/)

```bash
python -m pip install -r requirements.txt "vllm==0.20.2"
CUDA_VISIBLE_DEVICES=1 python evaluate.py \
  --model outputs/run/solver --output outputs/gsm8k
```

两种后端都对每题进行一次贪心解码，默认最多生成 4,096 个 token。可以加 `--limit 10` 快速试跑前 10 题。输出目录须为新目录。

| 评测产物 | 内容 |
| --- | --- |
| `results.jsonl` | 逐题的标准答案、提取答案、判分、停止原因、生成长度和模型输出 |
| `summary.json` | 题数、答对数、准确率、截断数、后端和生成上限 |

## 离线运行

- 准备 GSM8K `main` 子集的 Arrow 文件 `gsm8k-train.arrow` 和 `gsm8k-test.arrow`，将 `--data-dir` 指向包含它们的目录。
- 训练时将 `--model` 指向完整的本地 Qwen3-0.6B 模型目录。评测时将 `--model` 指向训练导出的 `solver/` 目录。

## 训练与判分规则

1. 每题先由 Hacker 采样 3 条各 64 token 的前缀，生成前缀时屏蔽 EOS。Solver 对每个前缀采样 4 条续写，得到 12 条混合回答，并另外采样 4 条自主回答。采样温度为 1，每条回答的生成上限默认为 2,048 token，混合回答的上限包含前缀。
2. 提示词使用 Qwen3 原生聊天模板，关闭 thinking，并要求以 `#### <numeric answer>` 结束。训练奖励为 1 需要数字答案正确且生成 EOS。若出现 `####` 标记的答案，标记答案后的输出还须在 128 token 以内。评测时，正常结束的回答取最后一个数字作为答案，截断回答只提取带显式标记的答案。
3. 优势按各自组内标准化，公式为 `(值 - 均值) / (样本标准差 + 1e-4)`。全局组包含每题的 16 个奖励。前缀组包含 3 条前缀各自的平均续写奖励。每个后缀组包含同一前缀下的 4 个奖励。Hacker 对每条前缀计算 `1 - p + 2.5 × p × (1 - p)`，再在 3 条前缀间标准化，其中 `p` 是该前缀的续写成功率。
4. 第一阶段 Solver 使用全局优势。第二阶段混合回答的前缀和后缀分别使用 `0.25 × 全局优势 + 0.75 × 本段优势`。自主回答全程使用全局优势。Solver 的前缀 token 权重为 `0.5 × min(Solver 概率 / Hacker 采样概率, 4)`，概率比按整段前缀计算。其他 token 权重为 1。Solver 先对每条回答的实际生成 token 取平均，再对 16 条回答取平均。Hacker 对 3 条前缀取平均。
5. 两个角色均使用采样 KL。Solver 相对冻结基座的 KL 系数是 0.02。Hacker 相对更新前的 Solver 计算前缀 KL，系数从 1 开始，在 1–256 之间自适应调整。Solver 对截断回答仅保留 KL 项的梯度。优化器为 AdamW，学习率为 1e-6，权重衰减为 0.01，梯度范数裁剪为 1。

此实现使用单进程管理两张 GPU，AdamW 在各角色的设备上维护 FP32 权重和优化器状态，CUDA 前向使用 BF16 autocast。训练只保存最终模型。数值结果和显存占用可能与服务器上的 DeepSpeed 版本不同。

## 源码入口

| 文件 | 用途 |
| --- | --- |
| [train.py](train.py) | 采样、计算优势和损失、更新两个角色、保存最终模型 |
| [evaluate.py](evaluate.py) | 用 Solver 独立评测 GSM8K 测试集 |
| [modeling.py](modeling.py) | 读取数据、构建提示词、处理 token 和 Hugging Face 解码 |
| [grading.py](grading.py) | 数字答案提取、训练奖励和评测判分 |
| [smoke_test.py](smoke_test.py) | 离线 CPU 冒烟测试，检查损失、采样结构和训练评测入口 |

## 验证记录

2026-12-10 在 macOS CPU 上通过 `smoke_test.py`，使用 Python 3.12、PyTorch 2.11.0、Transformers 4.55.4 和 Datasets 5.0.1。

随源码提供的 2026-11-20 验证记录使用真实 Qwen3-0.6B 和官方 GSM8K，在 CUDA 上对两个训练阶段各执行了一次更新，并与 v15 对照损失、梯度、提示词和判分。vLLM 短测用 8-token 上限覆盖了 1,319 题，另以默认 4,096-token 上限评测了 2 题。
