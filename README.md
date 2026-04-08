# XSA on nanoGPT

基于 [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) 的 `Exclusive Self Attention (XSA)` 复现与竞赛化工程。

这个仓库的目标不是做一个“大而全”的训练框架，而是围绕论文 [Exclusive Self Attention](https://arxiv.org/abs/2603.09078) 搭一条清晰、可控、可展示的实验链路：

- 在 `nanoGPT` 上实现论文核心机制
- 跑 `baseline vs XSA` 的可比实验
- 用 `SwanLab` / `wandb` 记录训练与机制诊断
- 导出稳定的 JSON artifacts
- 用 `marimo` notebook 做比赛交付

当前仓库特别适合两阶段工作流：

1. 在本地 macOS 上做代码开发、单测、CPU smoke test、notebook 编排
2. 在 A800 服务器上做真正的训练、长上下文实验和 sweep

## 1. 本仓库做了什么

相比原始 `nanoGPT`，这里新增了以下能力：

- `head_dim` 与 `n_embd` 解耦
- 可选 `RoPE`
- token embedding 后可选 `post-embed LayerNorm`
- `XSA` 与 `Soft-XSA`
- `xsa_layer_indices` 支持 layer-selective XSA
- attention bias 诊断指标导出
- `SwanLab` 与 `wandb` 双日志入口
- 训练曲线 / 诊断结果 / sweep 结果导出为 JSON
- FineWeb 预处理脚本
- 面向 `marimo notebook competition` 的 notebook 模板

## 2. 目录结构

```text
.
├── model.py                              # GPT + RoPE + XSA 实现
├── train.py                              # 训练入口，支持 artifacts / SwanLab
├── tracking.py                           # wandb / SwanLab / JSON artifact 封装
├── config/
│   ├── train_xsa_smoke.py                # 本地 CPU smoke test
│   ├── train_xsa_proxy_355m.py           # 355M proxy XSA
│   ├── train_xsa_proxy_355m_baseline.py  # 355M proxy baseline
│   ├── train_xsa_1p76b.py                # 1.76B 主实验 XSA
│   └── train_xsa_1p76b_baseline.py       # 1.76B 主实验 baseline
├── data/
│   ├── fineweb/prepare.py                # FineWeb -> train.bin / val.bin
│   └── shakespeare_char/                 # 本地 smoke test 数据
├── scripts/
│   └── build_competition_artifacts.py    # 聚合实验输出为 notebook 资产
├── notebooks/
│   └── xsa_competition_notebook.py       # marimo notebook
├── artifacts/examples/                   # notebook 示例静态数据
└── tests/
    └── test_xsa.py                       # 单测
```

## 3. 核心方法说明

### 3.1 XSA

标准 attention 输出为 `Y`，XSA 会去掉 `Y` 在当前 token 的 self-value `v_i` 方向上的分量：

```text
Z = Y - proj_{v_i}(Y)
```

在实现里使用数值稳定版本：

```text
v_norm = normalize(v_i)
Z = Y - alpha * <Y, v_norm> * v_norm
```

其中：

- `alpha=1.0` 对应论文中的 hard XSA
- `alpha=0.0` 退化为 baseline
- `0 < alpha < 1` 是比赛里很适合展示的 `Soft-XSA`

### 3.2 Layer-selective XSA

如果设置 `xsa_layer_indices`，只会在指定层启用 XSA；否则默认所有层都开启。

这让我们能直接做：

- 只开前 1/3 层
- 只开后 1/3 层
- 隔层开启
- 全层开启

### 3.3 诊断指标

每次评估可额外采样 attention 诊断：

- `diag_attn_mean`
- `cos_y_vi_mean`
- `cos_z_vi_mean`
- 每层版本：
  - `layer_{i}/diag_attn_mean`
  - `layer_{i}/cos_y_vi_mean`
  - `layer_{i}/cos_z_vi_mean`

这些指标一方面会进 SwanLab / wandb，另一方面会落到 JSON artifact，供 notebook 使用。

## 4. 环境说明

### 4.1 本地 macOS

本地默认只承担：

- 代码开发
- 单元测试
- CPU smoke test
- notebook 编写和导入校验
- artifact 结构验证

不要求具备：

- CUDA
- FlashAttention 2
- 多卡 DDP
- 真正的大模型训练能力

### 4.2 A800 服务器

真正训练建议在 A800 环境进行，尤其是：

- `355M` proxy 实验
- `1.76B` baseline / XSA 主实验
- 长上下文 sweep
- `alpha` sweep
- layer-selective sweep

## 5. 安装

### 5.1 基础依赖

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` 包含：

- `torch`
- `numpy`
- `datasets`
- `tiktoken`
- `transformers`
- `tqdm`
- `wandb`
- `swanlab`
- `marimo`

### 5.2 macOS 提示

如果你只是在本地做开发，不一定需要把所有训练依赖都配到最优版本；只要能运行：

- `python3 -m unittest discover -s tests -v`
- `python3 train.py config/train_xsa_smoke.py --max_iters=1`

就够了。

## 6. 快速开始

### 6.1 跑单元测试

```bash
python3 -m unittest discover -s tests -v
```

当前单测覆盖：

- XSA 正交性是否近似成立
- `alpha=0` 是否退化为 baseline
- checkpoint 是否能正常保存和恢复

### 6.2 本地 CPU smoke test

先准备字符级 Shakespeare 数据：

```bash
python3 data/shakespeare_char/prepare.py
```

再运行一个极小训练：

```bash
python3 train.py config/train_xsa_smoke.py --max_iters=20 --eval_interval=5 --log_interval=1
```

这个实验的目的不是看模型效果，而是确认：

- 训练循环能跑通
- XSA 路径不会炸
- JSON artifacts 能正常写出

### 6.3 打开 marimo notebook

```bash
marimo edit notebooks/xsa_competition_notebook.py
```

如果还没有真实实验结果，notebook 会自动读取：

- [artifacts/examples/train_curves.json](/Users/wonster/Documents/VibeCoding/XSA/artifacts/examples/train_curves.json)
- [artifacts/examples/diag_bias_by_layer.json](/Users/wonster/Documents/VibeCoding/XSA/artifacts/examples/diag_bias_by_layer.json)
- [artifacts/examples/soft_xsa_alpha_sweep.json](/Users/wonster/Documents/VibeCoding/XSA/artifacts/examples/soft_xsa_alpha_sweep.json)
- [artifacts/examples/seq_len_sweep.json](/Users/wonster/Documents/VibeCoding/XSA/artifacts/examples/seq_len_sweep.json)
- [artifacts/examples/layer_selective_sweep.json](/Users/wonster/Documents/VibeCoding/XSA/artifacts/examples/layer_selective_sweep.json)

## 7. 数据准备

### 7.1 FineWeb

仓库提供了 FineWeb 预处理脚本：

```bash
python3 data/fineweb/prepare.py
```

默认会：

- 从 `HuggingFaceFW/fineweb` 的 `sample-10BT` 流式读取数据
- 默认读到约 `3B tokens` 就停止
- 不需要先完整下载整个 `10BT` 子集
- 默认将 Hugging Face 缓存写到 `data/fineweb/cache/`
- 使用 GPT-2 tokenizer
- 在线划分 train / val
- 生成：
  - `data/fineweb/train.bin`
  - `data/fineweb/val.bin`
  - `data/fineweb/meta.pkl`

说明：

- FineWeb 官方当前公开可见的 sample 档位里有 `10BT / 100BT / 350BT`，没有现成的 `3BT` 子集。
- 所以本仓库默认策略是：流式读取 `sample-10BT`，读到约 `3B tokens` 就停。
- 这样更适合当前的相对验证、长上下文 sweep 和比赛 notebook 交付，也避免了先完整下载 `10BT`。

可调参数：

- `--dataset`
- `--subset`
- `--split`
- `--val-frac`
- `--seed`
- `--text-column`
- `--output-dir`
- `--cache-dir`
- `--target-tokens`
- `--streaming` / `--no-streaming`
- `--progress-every`
- `--num-proc`

例如：

```bash
# 默认：流式读取 sample-10BT，读到约 3BT 就停
python3 data/fineweb/prepare.py

# 如果你想先做更轻量的 1BT 验证
python3 data/fineweb/prepare.py --target-tokens 1000000000

# 如果你后面想接近完整 10BT
python3 data/fineweb/prepare.py --target-tokens 10000000000
```

### 7.2 nanoGPT 数据格式

训练脚本沿用 `nanoGPT` 原始格式：

- `train.bin`
- `val.bin`
- `meta.pkl`

`meta.pkl` 至少应包含：

- `vocab_size`

如果是字符级数据，也支持从 `stoi` 自动推导 `vocab_size`。

## 8. 训练配置

### 8.1 smoke

文件：[config/train_xsa_smoke.py](/Users/wonster/Documents/VibeCoding/XSA/config/train_xsa_smoke.py)

用途：

- macOS / CPU 本地验证
- 极小模型
- 极短训练

### 8.2 355M proxy

文件：

- [config/train_xsa_proxy_355m.py](/Users/wonster/Documents/VibeCoding/XSA/config/train_xsa_proxy_355m.py)
- [config/train_xsa_proxy_355m_baseline.py](/Users/wonster/Documents/VibeCoding/XSA/config/train_xsa_proxy_355m_baseline.py)

用途：

- 比赛用低成本实验
- 长上下文 sweep
- `alpha` sweep
- layer-selective XSA

### 8.3 1.76B 主实验

文件：

- [config/train_xsa_1p76b.py](/Users/wonster/Documents/VibeCoding/XSA/config/train_xsa_1p76b.py)
- [config/train_xsa_1p76b_baseline.py](/Users/wonster/Documents/VibeCoding/XSA/config/train_xsa_1p76b_baseline.py)

主模型参数：

- `n_layer=30`
- `n_embd=2048`
- `n_head=24`
- `head_dim=128`
- `attn_dim=3072`

这是本仓库默认的主验证规格。

## 9. 训练命令

### 9.1 本地 smoke

```bash
python3 train.py config/train_xsa_smoke.py
```

### 9.2 A800 上跑 355M baseline / XSA

```bash
torchrun --standalone --nproc_per_node=8 train.py config/train_xsa_proxy_355m_baseline.py
torchrun --standalone --nproc_per_node=8 train.py config/train_xsa_proxy_355m.py
```

### 9.3 A800 上跑 1.76B baseline / XSA

```bash
torchrun --standalone --nproc_per_node=8 train.py config/train_xsa_1p76b_baseline.py
torchrun --standalone --nproc_per_node=8 train.py config/train_xsa_1p76b.py
```

### 9.4 命令行覆盖参数

延续 `nanoGPT` 风格，支持直接覆盖：

```bash
python3 train.py config/train_xsa_smoke.py --max_iters=50 --eval_interval=10
```

## 10. 配置项说明

训练入口 [train.py](/Users/wonster/Documents/VibeCoding/XSA/train.py) 目前支持的 XSA 相关关键配置：

- `head_dim`
- `rope`
- `rope_base`
- `post_embed_ln`
- `use_xsa`
- `xsa_alpha`
- `xsa_eps`
- `xsa_layer_indices`
- `track_attention_stats`
- `attention_stats_batches`
- `export_train_artifacts`
- `use_swanlab`
- `swanlab_project`
- `swanlab_workspace`
- `run_group`
- `run_name`

说明：

- `use_xsa=False` 时为 baseline
- `xsa_alpha=0.0` 等价于 soft-XSA 的 baseline 退化
- `xsa_layer_indices=()` 表示所有层启用
- `rope=True` 时关闭 learnable position embedding，改用 parameter-free positional path + RoPE

## 11. SwanLab / wandb

日志系统封装在 [tracking.py](/Users/wonster/Documents/VibeCoding/XSA/tracking.py)。

### 11.1 打开 SwanLab

在 config 里设置：

```python
use_swanlab = True
swanlab_project = "xsa"
swanlab_workspace = "your-workspace"
run_group = "main-1p76b"
run_name = "main-1p76b-xsa"
```

如果环境里没有安装 `swanlab`，训练会直接给出明确报错。

### 11.2 打开 wandb

```python
wandb_log = True
wandb_project = "xsa"
wandb_run_name = "proxy-355m-xsa"
```

### 11.3 当前会记录什么

训练中至少记录：

- `train/loss`
- `val/loss`
- `train/loss_step`
- `lr`
- `grad_norm`
- `tokens_seen`
- `throughput_tokens_per_s`
- `mfu`
- `gpu_mem_allocated_gb`

机制诊断记录：

- `diag_attn_mean`
- `cos_y_vi_mean`
- `cos_z_vi_mean`
- 每层版本

## 12. Artifacts

训练脚本会在 `out_dir/artifacts/` 下持续写出 JSON，供 notebook 直接消费。

默认包括：

- `train_curves.json`
- `diag_bias_by_layer.json`
- `run_metadata.json`
- `run_summary.json`

这些文件的设计目标是：

- 训练结束后不需要重新读 checkpoint
- notebook 在 CPU 环境直接读取静态文件即可展示

## 13. 聚合比赛结果

如果你把多个实验跑完了，可以用 [scripts/build_competition_artifacts.py](/Users/wonster/Documents/VibeCoding/XSA/scripts/build_competition_artifacts.py) 聚合成 notebook 所需的统一资产。

### 13.1 manifest 示例

```json
{
  "train_curves": [
    {
      "label": "baseline",
      "path": "out-xsa-1p76b-baseline/artifacts/train_curves.json"
    },
    {
      "label": "xsa",
      "path": "out-xsa-1p76b/artifacts/train_curves.json"
    }
  ],
  "diag_bias_by_layer": [
    {
      "label": "baseline",
      "path": "out-xsa-1p76b-baseline/artifacts/diag_bias_by_layer.json"
    },
    {
      "label": "xsa",
      "path": "out-xsa-1p76b/artifacts/diag_bias_by_layer.json"
    }
  ],
  "soft_xsa_alpha_sweep": [
    {
      "alpha": 0.0,
      "path": "out-alpha-0/artifacts/run_summary.json"
    },
    {
      "alpha": 1.0,
      "path": "out-alpha-1/artifacts/run_summary.json"
    }
  ],
  "seq_len_sweep": [
    {
      "seq_len": 2048,
      "baseline_path": "out-seq2048-baseline/artifacts/run_summary.json",
      "xsa_path": "out-seq2048-xsa/artifacts/run_summary.json"
    }
  ],
  "layer_selective_sweep": [
    {
      "mode": "last_third",
      "path": "out-last-third/artifacts/run_summary.json"
    }
  ]
}
```

### 13.2 聚合命令

```bash
python3 scripts/build_competition_artifacts.py \
  --manifest manifest.json \
  --output-dir artifacts
```

会生成：

- `artifacts/train_curves.json`
- `artifacts/diag_bias_by_layer.json`
- `artifacts/soft_xsa_alpha_sweep.json`
- `artifacts/seq_len_sweep.json`
- `artifacts/layer_selective_sweep.json`

## 14. marimo notebook 交付

notebook 文件是 [notebooks/xsa_competition_notebook.py](/Users/wonster/Documents/VibeCoding/XSA/notebooks/xsa_competition_notebook.py)。

结构固定为 5 段：

1. 直觉入口
2. 论文现象复现
3. 主实验结果
4. extension 结果
5. takeaways

当前 notebook 已具备：

- `Soft-XSA alpha` slider
- toy vector demo
- 主实验曲线展示
- 分层 bias / cosine 展示
- 长上下文 / alpha / layer-selective 表格

如果 `artifacts/` 下有真实结果，会优先读取真实结果；否则回退到 `artifacts/examples/`。

## 15. 推荐实验路线

### 15.1 第一阶段：确认实现正确

按这个顺序：

1. `python3 -m unittest discover -s tests -v`
2. `python3 data/shakespeare_char/prepare.py`
3. `python3 train.py config/train_xsa_smoke.py --max_iters=20`

### 15.2 第二阶段：proxy 讲故事

建议先在服务器跑：

- `355M baseline`
- `355M xsa`

然后扩展：

- seq length sweep
- `alpha` sweep
- layer-selective sweep

### 15.3 第三阶段：主实验

最后再跑：

- `1.76B baseline`
- `1.76B xsa`

主实验主要回答一个问题：

> 在 matched budget 下，XSA 是否真的带来更好的验证损失和更好的下游表现？

## 16. 本地验证过什么

截至当前版本，已经在 macOS 本地验证：

- 单测通过
- CPU smoke train 跑通
- notebook 可导入
- artifact 聚合脚本可运行

尚未在本地验证：

- CUDA 训练
- 多卡 DDP 长跑
- A800 上的真实 355M / 1.76B 训练
- 真实 SwanLab 在线日志可视化

这部分预期在服务器环境完成。

## 17. 常见问题

### 17.1 为什么本地跑得很慢？

因为本地 macOS 不是训练环境。这里只需要做：

- 开发
- 单测
- smoke test
- notebook

### 17.2 为什么 `marimo` / `swanlab` 导入失败？

说明依赖没装。先执行：

```bash
pip install -r requirements.txt
```

### 17.3 为什么训练输出里 `mfu` 是 `n/a`？

在 CPU 上不会计算有意义的 GPU MFU；这是正常的。本指标主要用于服务器训练监控。

### 17.4 为什么 `meta.pkl` 没有 `vocab_size` 也能跑？

字符级 Shakespeare 数据使用 `stoi` / `itos`，训练脚本会自动从 `stoi` 推导词表大小。

## 18. 后续建议

如果接下来要上 A800，建议先补这几样：

1. 服务器专用启动脚本
2. `alpha sweep` 的批量命令模板
3. `seq_len sweep` 的批量命令模板
4. 下游评测脚本
5. 将 notebook 图表从 HTML/SVG 简图升级为更强交互图

如果你需要，我下一步可以继续补：

- `A800 训练 runbook`
- `sweep shell scripts`
- `下游评测入口`
- `SwanLab dashboard 组织方案`
