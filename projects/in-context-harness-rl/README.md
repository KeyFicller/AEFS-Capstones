# In-Context Harness RL

让通用 Agent 根据任务完成度和 token 消耗改进自身 harness，并在留出题上检验收益。

## 跑起来

```bash
./start.sh setup in-context-harness-rl        # 安装这个项目所需的共享依赖
bash projects/in-context-harness-rl/scripts/install-model.sh # 启动 Ollama 后安装 DeepSeek-R1 蒸馏模型（924 MB）
./start.sh run in-context-harness-rl run --help # 查看实验参数
./start.sh run in-context-harness-rl run --train train.jsonl --holdout holdout.jsonl --output report.json # 每行包含 id、prompt、answer
./start.sh test projects/in-context-harness-rl # 单元测试
```
