# 波士顿房价预测实验台

这是一个房价回归课程实验。交互网页可以调整街区特征、观察两层隐藏层的 ReLU 输出，并对照训练曲线和 102 条测试预测。

## 打开交互网页

在本地用浏览器打开 `docs/index.html`。若用 GitHub Pages 发布，在仓库的 **Settings → Pages** 中选择 **Deploy from a branch**，再选择 **main** 分支的 **/docs** 文件夹。

滑块会用训练好的模型重新计算预测值。训练曲线和测试表展示的是原实验的结果。

## 复现实验

以下命令适用于已安装 64 位 Python 3.12 的 Windows 电脑。在仓库文件夹内打开 PowerShell 后执行。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\code\boston_experiment.py --out .\boston_results
```

首次运行时，Keras 会下载 Boston Housing 数据并保存在本地缓存。实验使用 TensorFlow 2.21.0 和 Keras 3.15.1，原始报告运行时使用 Python 3.12.14。

| 文件 | 内容 |
|---|---|
| `results/metrics.json` | 三种模型的测试指标、数据划分和训练轮次 |
| `results/history.csv` | 每轮的训练误差和验证误差 |
| `results/predictions.csv` | 真实房价和三种模型的逐条预测 |

实验使用 324 条训练、80 条验证和 102 条测试记录。原始实验共训练 109 轮，恢复第 79 轮的权重。神经网络在测试集上的 MAE 为 3.279 千美元。

数据来源为 [Keras Boston Housing 数据集](https://keras.io/api/datasets/boston_housing/)。数值反映历史房价。
