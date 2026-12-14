# CW Attack 与 BadNets 课程项目

## 环境
Python 3.9+、PyTorch、torchvision。当前包可由 `pip install torch torchvision` 安装。

## 文件
- `attacks.py`：CW-L2（含 targeted / untargeted）和 BadNets 方块触发器、批次投毒函数。
- `run_experiment.py`：FashionMNIST 训练与攻击评估入口。首次运行需要联网下载数据集。
- `report.md`：按课程论文模板组织的报告草稿。未运行脚本前不应将预期值当作实验结果。

## 运行
从本目录执行：
```bash
python run_experiment.py --epochs 5 --poison-rate 0.1
```
训练结果及 JSON 指标写入 `results/`。脚本默认 CPU；可用 `--device cuda` 选择 GPU。
