项目结构：
project/
│
├── main.py
├── models/
│   ├── autoencoder_transformer.py
│   ├── transformer_fcnn.py
│   ├── autoencoder_cnn_transformer.py
│   ├── autoencoder_cnn_lstm.py
│   ├── cnn_lstm.py
│   ├── autoencoder_fcnn.py
│   ├── cnn_fcnn.py
│   └── __init__.py
├── data/
│   ├── genetic_marker_matrix_M.csv
│   └── Grainyield_adjusted.csv
└── utils/
    ├── data_loader.py
    └── __init__.py

执行代码:

执行代码的过程通常涉及以下几个步骤：

安装依赖：确保你已经安装了所需的 Python 包。
准备数据：确保数据文件位于正确的路径。
运行脚本：通过命令行运行 main.py 脚本，并传递适当的参数。
步骤 1：安装依赖
首先，确保你已经安装了所需的 Python 包。可以使用 requirements.txt 文件来管理依赖项，并通过 pip 安装：

复制代码pip install -r requirements.txt
假设 requirements.txt 文件内容如下：

复制代码torch
scikit-learn
matplotlib
scipy
步骤 2：准备数据
确保你的数据文件位于正确的路径，例如：

data/genetic_marker_matrix_M.csv
data/Grainyield_adjusted.csv
步骤 3：运行脚本
通过命令行运行 main.py 脚本，并传递适当的参数。例如：

复制代码python main.py --model autoencoder_transformer --epochs 100 --lr 0.001

复制代码pip install -r requirements.txt安装依赖
详细命令行参数说明
--model：选择要使用的模型类型，例如 autoencoder_transformer、transformer_fcnn 等。
--epochs：设置训练的轮次，默认为 100。
--lr：设置学习率，默认为 0.001。
示例命令
复制代码python main.py --model transformer --epochs 1000 --lr 0.001
运行结果
运行上述命令后，脚本将会加载数据，初始化并训练模型。训练过程中，每隔10个 epoch 会打印一次损失值。训练完成后，脚本会计算并打印评估指标，最后会生成和显示训练损失曲线和评估指标图。