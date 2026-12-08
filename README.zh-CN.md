# EnergyHub-Surrogate：多能源调度代理实践

用电、热、气、氢和电池组成的单能源枢纽练习优化代理建模。先生成场景并求解线性调度，再训练 Transformer 或变分 BNN。另一个示例微调 TinyTimeMixer，预测调度所需的负荷、可再生出力和价格。

[英文说明](README.md) · [模型方程](docs/methodology.md) · [数据格式](docs/data.md) · [范围与扩展](docs/research-alignment.md)

## 内容

| 任务 | 方法 | 结果 |
|---|---|---|
| 调度预测 | Transformer 掩码重建预训练，再用调度标签微调 | [基础实验](results/benchmark.md) |
| 贝叶斯调度代理 | 随机权重 BNN、解析 KL 正则化和能量平衡损失 | [BNN 实验](results/bnn-ttm.md) |
| 输入预测 | 冻结 TinyTimeMixer 骨干，微调解码器和预测头 | [TTM 实验](results/bnn-ttm.md) |
| 约束修复 | 最小化缩放 L1 距离的线性规划 | [方法](docs/methodology.md) |

设备包括热电联产、燃气锅炉、热泵、电解槽、燃料电池和储能。模型使用 MW、MWh 和 EUR/MWh，详细字段见数据文档。

## 运行

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
python -m energyhub.demo --output outputs/demo
```

默认实验包含 192 个无标签场景、96 个有标签训练场景，以及各 24 个校准、测试和压力场景。每个场景为 12 小时。运行后保存数据、权重、训练记录和指标。

仓库中的 BNN 和 TTM 权重可直接用于推理，训练及加载命令见 [bnn-ttm.md](docs/bnn-ttm.md)。TTM 使用 IBM 的预训练权重，微调了 36 个参数张量；合成测试集上的标准化 MAE 从 0.349 降至 0.116。

## 实验范围

数据由合成生成器产生，网络采用单枢纽线性近似。模型没有交流潮流、管网压力、热传输延迟和 N−1 约束；电池充放电采用连续松弛。

物理损失仍会留下平衡误差，后处理优化负责满足当前模型的约束。在这个小算例上，预测加修复比直接求解调度更慢。单模型对照未显示稳定的预训练收益，BNN 的压力测试区间覆盖也较差，结果报告中保留了这些现象。

当前实验使用单个训练种子。真实数据、多拓扑泛化和控制器/HIL 验证有待补充。

代码采用 MIT 许可证；由 TTM 衍生的权重保留 Apache-2.0 许可证及上游模型说明。
