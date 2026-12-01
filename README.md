# C&W攻击方法实现与实验评估

代码仓库地址：https://github.com/lijzzzz/cw-attack-reproduction

本仓库是《新技术安全》课程报告中C&W攻击部分的配套代码与实验证据。实现依据Carlini与Wagner发表于IEEE S&P 2017的论文《Towards Evaluating the Robustness of Neural Networks》，在MNIST与CIFAR-10上实现L0、L2、L∞三种定向攻击，并完成目标函数消融、置信度扫描、基线攻击对比、对抗训练防御和多种子稳定性实验。

完整实验权重见随课程作业提交的`CW Attack攻击提交包.zip`。本仓库只放代码、文本结果和图表，不放Word报告、姓名学号、模型权重与数据集。

## 目录结构

```text
.
├── README.md                         # 本说明
├── requirements.txt                  # Python依赖
├── train_models.py                   # 训练清洁基线模型
├── exp1_l2.py                        # L2主实验与10×10源-目标矩阵
├── exp2_norms_objectives.py          # 三种范数对比及目标函数记录
├── exp2b_objectives.py               # 七个目标函数消融
├── exp3_kappa_cifar_baseline.py      # κ扫描、CIFAR-10、基线对比
├── exp4_defense_multiseed.py         # 对抗训练防御与多种子重复
├── show_results.py                   # 从results/读取真实结果并打印摘要
├── src/
│   ├── cw.py                         # C&W三种攻击与f1–f7目标函数
│   ├── baselines.py                  # FGSM / I-FGSM / DeepFool
│   ├── models.py                     # MNIST / CIFAR-10分类网络
│   ├── data.py                       # 数据集加载
│   ├── eval.py                       # 评估口径
│   └── utils.py                      # 公共工具
├── results/
│   └── *.csv / *.json                # 逐样本记录与汇总指标
└── figures/                          # 报告使用的实验图表
```

## 环境依赖

```bash
pip install -r requirements.txt
```

使用Python 3.11与CPU版PyTorch即可运行。MNIST与CIFAR-10由torchvision接口自动下载。

## 复现步骤

`results/`中已附带实验产出的CSV和JSON。若只需核对报告数字，可直接执行第3步。

```bash
# 1. 训练清洁基线
python train_models.py --dataset mnist --epochs 6 --seed 42
python train_models.py --dataset cifar10 --epochs 8 --seed 42

# 2. 依次运行实验
python exp1_l2.py --device cpu --samples 200 --max-iter 600 --bsteps 5 --batch 10 --seed 42 --save-adv
python exp2_norms_objectives.py --device cpu --samples 40 --max-iter 400 --bsteps 4 --seed 42
python exp2b_objectives.py --device cpu --samples 40 --max-iter 400 --bsteps 4 --seed 42
python exp3_kappa_cifar_baseline.py --device cpu --samples 40 --seed 42
python exp4_defense_multiseed.py --device cpu --samples 40 --seed 42

# 3. 打印复现摘要
python show_results.py --workdir .
```

若需要跳过训练，可从随作业提交的`CW Attack攻击提交包.zip`中取出`results/*.pt`权重文件，放入本仓库的`results/`目录。

## 实现要点

- `src/cw.py`按论文Sec. VI实现L2/tanh变量替换、修正二分查找c、L0迭代固定像素策略与L∞递减τ惩罚。
- `objective_by_name()`完整实现f1–f7，支持κ置信度参数；成功判定以模型实际预测为准，不使用目标函数值代替。
- 所有距离均在归一化到[0,1]的像素上计算，L0为改变像素数，L2为欧氏距离，L∞为最大像素差。
- 定向目标固定为`(y+1) mod 10`，与真实标签不同。
- `exp2_objectives.csv`由`exp2b_objectives.py`单独生成；`exp4`默认先训练对抗模型，也可在权重存在时使用`--skip-train`跳过训练。
