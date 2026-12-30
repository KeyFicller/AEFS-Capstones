# drunken-gpt

在真实开源因果语言模型（Qwen2.5 / Qwen3 / Llama / GPT-2）的架构层与推理运行时按模块注入可控白盒扰动，支持本地 PyTorch Web 实验台与纯前端 WebGPU / WASM 双端并排对照清醒基线与 0–5 杯梯度退化。

![流程图](graph.png)

两条耦合链路：上层通过自定义 `drunken_attn` 与前向 Hook 逐点扰动 `Embedding` → `RoPE` → `Self-Attention`（1/x 稀疏掩码 / Sink 保护 / Softmax 温度 / 头丢弃）→ `Residual Skip` → `FFN`；下层在显式 `Prefill → Decode` 循环中按 `Phase Gate` 控制激活阶段，串联 `DrunkenCache`（FIFO vs StreamingLLM 驱逐与累积漂移）和 `Sampling Pipeline`，每步由 `StepProbe` 采集熵、注意力保留率与 KV 驱逐量。

## 跑起来

```bash
./start.sh setup                                                        # 共享 .venv + 依赖，只需一次
./start.sh run drunken-gpt models                                       # 查看本机 HF 缓存中可离线加载的 CausalLM
./start.sh run drunken-gpt serve                                        # 启动本地 PyTorch 白盒对照 Web 实验台（127.0.0.1:8765）
./start.sh run drunken-gpt browser                                      # 启动纯前端 WebGPU / WASM 浏览器实验台（127.0.0.1:8766）
./start.sh run python projects/drunken-gpt/eval/ablation_demo.py        # 命令行多预设单变量消融与强度缩放演示
./start.sh run drunken-gpt eval                                         # 五组配对复述 0–5 杯确定性消融，写 eval/results.jsonl
./start.sh test projects/drunken-gpt                                    # Python 单测
node --test projects/drunken-gpt/tests/drinks.test.mjs                  # 浏览器引擎 0–5 杯单调性与 RNG 解耦单测
```
