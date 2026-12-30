# PROJECT.md — drunken-gpt

- **项目**：drunken-gpt / 所属 Phase：架构与推理白盒消融实验（LLM Architecture & Inference Lab）
- **状态**：本地 PyTorch 实验台（FastAPI + SSE）与纯前端 WebGPU / WASM 实验台双端可用；`drunken-gpt eval` 子命令产出确定性消融读数 `eval/results.jsonl`；Python 单测 `11 passed`、浏览器引擎 Node 单测 `2 passed`。

## 目标与范围

- **目标**：把开源因果语言模型（Qwen2.5 / Qwen3 / Llama / GPT-2）拆成可独立调参的白盒模块，在不改模型权重文件的前提下，对**架构层**（Embedding、RoPE、Self-Attention 1/x 稀疏掩码 / Attention Sink / Softmax 温度 / 头丢弃、残差跳层、FFN）与**推理运行时**（Prefill vs Decode 阶段门控、KV Cache FIFO vs StreamingLLM 驱逐与累积漂移、采样管线 Logits 噪声 / 双向重复惩罚 / Top-K / Top-P）逐点注入「0–5 杯」梯度扰动，实时对照清醒基线（Sober Baseline）。
- **不做**：不训练或微调模型权重；不依赖云端闭源 LLM API（全部基于本机 HuggingFace 缓存权重或浏览器端 WebGPU / 4-Worker WASM SIMD128 离线推理）。

## 架构

Python 端均在 `src/drunken_gpt/` 下，纯浏览器 WebGPU / WASM 端在 `browser/` 下（注：避免取名 `docs/` 被根仓库 `.gitignore` 忽略）：

| 路径 | 职责 |
| --- | --- |
| `src/drunken_gpt/config.py` | `DrunkConfig`（全部扰动参数与 `is_sober` / `scaled`）、9 组教学预设 `PRESETS`、与浏览器端对齐的 11 组 0–5 杯校准表 `DRINK_PROFILES` / `drink_config` |
| `src/drunken_gpt/injectors/state.py` | `DrunkRuntimeState` 与单步探针 `StepProbe`；使用独立 CPU `torch.Generator` 保证跨设备（CPU / MPS / CUDA）掩码确定性 |
| `src/drunken_gpt/injectors/attention.py` | 注册到 Transformers `ALL_ATTENTION_FUNCTIONS` 的 `drunken_attn`：1/x 随机稀疏掩码、Attention Sink 与近期窗口保护、按头/共享掩码、Softmax 温度缩放、注意力头丢弃 |
| `src/drunken_gpt/injectors/hooks.py` | `DrunkInjectorContext` 上下文管理器：挂载 Embedding 高斯噪声、RoPE 相位旋转抖动、残差流随机跳层、FFN 神经元丢弃与噪声；退出时 100% 还原原模型状态 |
| `src/drunken_gpt/cache.py` | `DrunkenCache`（继承 `DynamicCache`）：支持纯 FIFO 滑窗驱逐与保留首段 Sink 的 StreamingLLM 驱逐，以及 Decode 步历史 KV 累积漂移噪声；Prefill 阶段先完成全序列因果注意力再统一执行窗口截断 |
| `src/drunken_gpt/sampler.py` | 透明 7 步采样管线（原始 Softmax → Logits 噪声 → 支持 `<1.0` 复读放大的重复惩罚 → 温度 → Top-K → Top-P → 多项分布采样）与 Top-5 候选遥测；采样 PRNG 固定在 CPU 以保证跨设备同种子一致 |
| `src/drunken_gpt/engine.py` | 离线扫描本机 HF 缓存 `discover_local_models` 与显式两阶段 `Prefill → Decode` 生成器 `DrunkenEngine`（设备与精度均可显式覆盖） |
| `src/drunken_gpt/web/server.py` | FastAPI + SSE 双栏流式对照实验台（`GET /`、`GET /api/models`、`GET /api/presets`、`POST /api/compare/stream`） |
| `src/drunken_gpt/evaluate.py` | 五组水果—数字配对复述基准（`FIVE_PAIR_PROMPT`）0–5 杯扫描与 4-gram 复读率统计，输出 `eval/results.jsonl` |
| `src/drunken_gpt/viz.py` | 无头 Matplotlib 生成双层扰动拓扑图 `graph.png` |
| `src/drunken_gpt/cli.py` | 统一入口 `drunken-gpt`（`serve` / `browser` / `models` / `eval` / `flow`） |
| `browser/` | 零后端浏览器版实验台：Safetensors 分片加载、BPE 分词器、WebGPU 计算着色器 + 4-Worker WASM SIMD128 矩阵向量引擎及 0–5 杯预录对照 |

**图产物**：`graph.png` 由 `./start.sh run drunken-gpt flow` 生成，README 只放这一张架构图。

## 技术栈

Python 3.11+（根仓库共享 `.venv`，不新增第三方依赖）：`torch`（设备按 CUDA → MPS → CPU 自动选取，CUDA/MPS 默认 `bfloat16`、CPU 默认 `float32`，支持 `--device` / `--dtype` 显式配置）、`transformers`、`pydantic`、`fastapi`、`uvicorn`、`typer`、`rich`、`matplotlib`、`pytest`。前端实验台为原生 ES Module + WebGPU + WebAssembly SIMD128（Node 原生 `node:test` 单测）。

## 指标与基线

- **基准任务**：五组配对精确复述（`Apple-17, Banana-42, Grape-83, Melon-26, Orange-59`，固定 `seed=42`、`max_new_tokens=80`）。每组原始 `<词>-<数字>` 在输出中命中记 1 分（去重后满分 `5/5`），同时记录字符级 4-gram 重复率 `repeat_4`、步均采样熵 `mean_entropy`、实际注意力保留率 `mean_attn_kept` 与累计 KV 驱逐 token 数 `kv_evicted_total`。
- **清醒基线（0 drinks）**：所有白盒扰动关闭，与 HuggingFace 原生 `eager` 前向 logits 在 `fp32` 下最大绝对误差为 `0.0`，配对复述得分为 **`5/5`**。
- **实测读数**（`Qwen/Qwen2.5-0.5B-Instruct`，MPS `bfloat16`，`seed=42`，全部来自 `eval/results.jsonl`）：

| 扰动配置（Profile） | 0 杯（基线） | 1 杯 | 2 杯 | 3 杯 | 4 杯 | 5 杯 | 退化机理 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `attn_sparse_mid`（中深层 1/x 稀疏，保 Sink） | **5/5** | 1/5 | 1/5 | 1/5 | 1/5 | 0/5 | 语法仍通顺，但中深层随机丢弃历史 KV 后迅速丢失精确跨距拷贝约束 |
| `attn_no_sink`（全层稀疏，拔除 Sink 保护） | **5/5** | 4/5 | 1/5 | 0/5 | 0/5 | 0/5 | 仅将保留率降至 `0.87`（2 杯）即崩塌，`0.78`（3 杯）起彻底失焦（复现 Attention Sink 效应） |
| `attn_blur`（注意力 Softmax 高温模糊） | **5/5** | 5/5 | 5/5 | 5/5 | 0/5 | 0/5 | 温度 ≤ `1.87` 仍能靠峰值对齐拷贝；升至 `2.40`（4 杯）后权重彻底平坦化 |
| `rope`（RoPE 旋转相位抖动） | **5/5** | 5/5 | 0/5 | 0/5 | 0/5 | 0/5 | `0.02` rad 轻微抖动可容忍，`0.04` rad（2 杯）起相对位置错位导致配对张冠李戴 |
| `layer_skip`（中段残差随机跳层） | **5/5** | 5/5 | 3/5 | 0/5 | 0/5 | 0/5 | 6% 跳层率无损（验证残差流冗余），13% 降至 `3/5`，≥ 21% 丢失大部分事实搬运 |
| `kv_cache`（KV 窗口截断 + 累积噪声） | **5/5** | 5/5 | 5/5 | 5/5 | 0/5 | 0/5 | 窗口 ≥ 40（1–3 杯，保 Sink）足以覆盖题目配对；窗口缩至 32/16（4–5 杯）后题目词条被驱逐 |

## 预算

纯本地/浏览器推理，零外部 API 调用成本。默认评测扫描（6 组 Profile × 6 个等级 = 36 次生成，每次上限 80 tokens）在 Apple Silicon MPS（`Qwen2.5-0.5B-Instruct` `bfloat16`）上总耗时约 40 秒。

## 交付物

- 命令：
  - PyTorch 交互实验台：`./start.sh run drunken-gpt serve`（兼容旧别名 `./start.sh run drunken-lab`）
  - 浏览器 WebGPU/WASM 实验台：`./start.sh run drunken-gpt browser`
  - 确定性评测：`./start.sh run drunken-gpt eval`
  - 架构流程图生成：`./start.sh run drunken-gpt flow`
- 结果：`projects/drunken-gpt/eval/results.jsonl`
- 图表：`projects/drunken-gpt/graph.png`

## 风险

- **极短 `kv_max_len` 与 Prefill 因果掩码冲突**：若在 Prefill 前向中途截断 KV Cache，会导致前段查询位置的因果掩码出现全 `-inf` 行并在 Softmax 后产出 `NaN`；`DrunkenEngine` 已通过 `cache.defer_eviction` 在 Prefill 完成后统一执行 `cache.apply_eviction()` 规避，并由 `test_engine_handles_prefill_longer_than_kv_max_len_without_nan` 回归守护。
- **跨设备浮点舍入差异**：虽然掩码与采样 PRNG 已统一固定在 CPU，`bfloat16` / `float16` / `float32` 矩阵乘法的舍入差异在高熵临界点仍可能改变个别采样分支；需要严格逐位对齐时显式传 `--device cpu --dtype fp32`。
