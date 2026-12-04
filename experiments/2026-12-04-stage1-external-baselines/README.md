# Stage 1 调药后生命体征预测基线

2026-12-04。相同患者划分下，比较动作条件 GRU、TFT-multi、零样本 Chronos-2、末次观测延续（LOCF）以及项目的 M1、M2。主指标为调药后 2–4 小时平均动脉压（MAP）的患者等权绝对误差，单位为 mmHg，越低越好。

| 模型 | 开发集三折折外 | MIMIC 预留集 | eICU 外部队列 | MIMIC 差值（模型减 M2）及配对 95% 区间 |
| --- | ---: | ---: | ---: | --- |
| M2 四路径模型 | 8.089 | 8.115 | 8.355 | 参照 |
| M1 | 8.099 | 8.123 | 8.383 | +0.009［+0.003，+0.015］ |
| 动作条件 GRU | 8.145 | 8.098 | 8.112 | −0.016［−0.073，+0.045］ |
| TFT-multi | 8.264 | 8.130 | 8.020 | +0.015［−0.045，+0.079］ |
| Chronos-2 零样本 | 9.187 | 9.110 | 8.791 | +0.995［+0.850，+1.152］ |
| LOCF | 10.468 | 10.469 | 10.015 | +2.354［+2.155，+2.564］ |

三个队列有可评晚期 MAP 的分别为 3,120 人 / 42,898 段、1,707 人 / 22,789 段、120 人 / 1,519 段。对每个片段，先在有观测的 2、2.5、3、3.5、4 小时时点平均误差，再在患者内平均，最后对患者等权平均。模型差值按配对患者重采样 2,000 次。开发折外先对三个种子的绝对误差取平均。MIMIC 预留集及 eICU 先汇总三个种子的预测，再计算误差。MIMIC 预留集已用于既往分析。[M1、M2 原始评测](../2026-12-04-integrated-model/)

M2 在开发折外领先两种监督基线。MIMIC 预留集上，GRU 和 TFT 相对 M2 的误差差值都小于 0.02 mmHg，区间均跨零。eICU 上 TFT 的点估计最低，相对 M2 的差为 −0.335 mmHg［−0.737，+0.045］。

## 模型与剂量信息

监督基线从头训练，共用 48 个半小时时步、34 个历史输入通道和 2 个未来剂量通道，每半小时预测一次心率与 MAP，最长 4 小时。GRU 使用两层 96 维编码器和解码器，共 179,142 个参数。TFT 使用 24 维状态、4 个注意力头，共 180,942 个参数。TFT 上游输出层缩进修正记录在 `code/launch.sh`。两组均拟合 0.05、0.50、0.95 分位数，最多 18 轮，按验证患者的晚期 MAP 误差选轮。每组训练三个种子 1203、1204、1205，含全开发集拟合和三折折外拟合，共 24 个检查点。[TFT-multi 上游实现](https://github.com/rosie068/TFT-multi)

Chronos-2 使用公开权重做零样本推理。每个预测时距只提供截至该时距的剂量前缀。M1、M2 使用既有预训练权重，点预测取混合分布均值，三个新增模型使用中位数。实际剂量条件下的轨迹评测使用事后记录的剂量路径。固定剂量对照使用起报时最后可见的两路剂量。[Chronos-2 模型](https://huggingface.co/amazon/chronos-2)

## 结果文件

- [开发集折外汇总](oof_scores.json) 包含 HR、MAP 的晚期误差、有效分母及相对 M2 的配对区间。
- [预留集与外部队列汇总](independent_scores.json) 包含升量、减量、停药分组，逐时距误差、90% 区间覆盖率和宽度，以及预留集监督基线的实际剂量与固定剂量对照。
- [运行记录](run_metadata.json) 给出各拟合的选轮、验证曲线、批大小和显存探测结果。[GPU 采样](dev_active_gpu.txt) 给出开发集 Chronos-2 推理时的设备实测值。
- [检查点 SHA-256 清单](checkpoints.sha256) 对应 6 个全开发集和 18 个折外 GRU、TFT 权重。持有权重时，可在其目录运行 `sha256sum -c /path/to/checkpoints.sha256` 校验。

## 在已有项目环境中复算

把 [code](code/) 中的脚本放在独立的私有运行目录中并进入该目录。使用 Linux、Bash、CUDA 和项目的 Python 3.10 / PyTorch 2.4.1 环境。`BASELINE_FINAL_DIR` 指向包含 `trajectory.py`、`benchmark1.py`、M1/M2 检查点、原评分卡、`reserved/` 和 `eicu/` 的项目目录。复算还需要沿用原项目同级的开发分片及模型依赖。公开汇总表可直接读取。

```bash
set -e
export BASELINE_FINAL_DIR=/path/to/csd_final_integrated_20261204
export BASELINE_PYTHON="$(command -v python)"
bash setup.sh
bash launch.sh
for fold in 0 1 2; do
  bash idle.sh cv bash cv.sh "$fold" >"cv_${fold}.log"
done
bash idle.sh reference "$BASELINE_PYTHON" reference.py
for shard in 0 1 2 3 4 5; do
  bash idle.sh chronos ./chronenv/bin/python foundation.py "$shard" 6
done
for shard in 0 1 2; do
  bash idle.sh chronos-dev ./chronenv/bin/python foundation.py "$shard" 3 dev
done
"$BASELINE_PYTHON" score_baselines.py independent
"$BASELINE_PYTHON" score_baselines.py oof
```
