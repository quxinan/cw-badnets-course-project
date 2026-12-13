# CW Attack 与 BadNets 课程项目

课程实验复现：Fashion-MNIST 上的 CW-L2 对抗攻击与 BadNets 后门攻击。

## 环境
Python 3.9+、PyTorch、torchvision。安装：`pip install torch torchvision`

## 运行
`python run_experiment.py --epochs 5 --poison-rate 0.1`
首次运行会下载 Fashion-MNIST；结果写入 `results/metrics.json`。

## 已测结果
seed=7，CPU，5 epochs，poison rate=0.1：clean accuracy 90.51%；BadNets ASR 99.90%；CW untargeted success 96.00%（100 samples）；mean L2=0.9097188711。
