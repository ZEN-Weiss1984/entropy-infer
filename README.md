# Entropy Infer

**末层输出熵相近时，跨层预测变化还能告诉我们什么？**

这个仓库用 Qwen3-8B 思考模式研究 token 的输出熵、逐层预测收敛，以及改选候选词对后续生成的影响。

[小型验证报告](docs/ABCD-pilot-plan-results.md) · [64 例离线阅读器](docs/ABCD-64-cases.html) · [主档统计和分支结果](results/runs/primary/analysis/report.md) · [复核档统计](results/runs/robustness/analysis/report.md) · [早期方案](docs/Entropy-Depth-Plan.md)

## 目前观察到的现象

AIME 2024 与 2025 的 60 道题、480 条主档轨迹，共计 7,288,742 个有效思考位置。熵与首次收敛层的平均秩相关为 **−0.074**。高熵组减低熵组的晚收敛率差，在首次达标口径下为 **−2.38 个百分点**，在持续达标口径下为 **+4.58 个百分点**。

| 首次接近末层分布 | 低熵 | 高熵 |
|---|---:|---:|
| 早，1–30 层 | A　38.65% | B　12.37% |
| 晚，31–36 层 | C　37.94% | D　11.04% |

高熵阈值来自 MATH-500 校准集第 80 百分位，约为 0.534107 nat。首次达标使用 JSD ≤ 0.5 bit，持续达标要求之后各层始终满足这一条件。四格只描述可观测的读出特征。位置处在数学推导中时，实际生成的 token 也可能只是空格。

![按末层熵分箱的首次及持续晚收敛率](docs/ABCD-entropy-bins.svg)

3,840 条分支续写中，D−B 与 C−A 的答对率差平方估计区间都跨零。另有 8 题的小型配对验证。奖励采样未满足正负样本要求，未进行 RL 参数更新。详见[配对覆盖情况](docs/Qwen3-8B-pair-coverage.md)与[判分复核](results/checks/grading/report.md)。

## 在本地阅读和复核

克隆后用浏览器打开 `docs/ABCD-64-cases.html`。GitHub 的文件预览不会执行阅读器中的 JavaScript。可先看前缀和实际输出词，标注词与所在步骤，再揭示分组及逐层曲线。[试标文件](docs/ABCD-ai-labels.json)来自 AI 局部盲读，尚未做独立人工标注。

在仓库根目录运行下列命令即可复核已有快照，无需模型或 GPU。前两项仅使用 Python 标准库，第三项另需 NumPy。统计脚本会重新写入 `results/pilot/` 中的同名汇总文件。

```bash
python -B docs/ABCD_case_checks.py
python -B pilot/audit_pilot.py
python -B pilot/increment.py
```

- [experiment/](experiment/) 提供数据准备、生成、逐层回放、匹配、分支实验与测试。补充分析在 [checks/](experiment/checks/)。
- [pilot/](pilot/) 提供案例抽样、读出对照、局部干预、师生分布比较和训练可行性检查。
- [results/](results/) 保存主档、复核档、分支判分、8 条案例轨迹和小试记录。全量长轨迹、模型权重和临时缓存未收录。复核采样统计使用逐条判分，原始 RL 采样文件存在时还会检查其一致性。

## 运行测试

建议使用独立的 Python 3.11 环境。安装匹配主机的 PyTorch 后安装依赖。Node.js 可用于阅读器交互模拟。下列测试使用本地快照和合成样本。

```bash
python -m pip install -r requirements.txt
python -B -m unittest discover -s experiment -b
python -B -m unittest discover -s experiment/checks -b
python -B -m unittest discover -s pilot -b
```

## 重新采样

仅在已获分配的 Linux GPU 环境中使用。按[冻结清单](experiment/frozen-manifest.json)核对数据来源和版本，生成题单后运行短序列检查。需要网络访问公开题库，模型可通过 `--model` 指定已有的 Qwen3-8B 目录。

```bash
python experiment/data8.py --public --out experiment/data
python experiment/run8.py --backend hf --until smoke --model /path/to/Qwen3-8B
```

调度环境沿用已有的 `CUDA_VISIBLE_DEVICES`。直接分配的独立主机可设置 `ENTROPY_DIRECT=1` 并指定获配 GPU。生成器会校验题单哈希，若上游数据变化，请对照清单中的版本与行数。后续阶段可用 `--until calibration`、`--until primary`、`--until descriptive` 或 `--until all`。完整实验的开销远大于短序列检查。

题目来源为 [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500)、[AIME 2024](https://huggingface.co/datasets/HuggingFaceH4/aime_2024)、[AIME 2025](https://huggingface.co/datasets/MathArena/aime_2025) 和 [HMMT Feb 2025](https://huggingface.co/datasets/MathArena/hmmt_feb_2025)。主模型为 [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)，辅助对照为 [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)。
