import argparse
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_squared_error
from scipy.stats import pearsonr
from models.autoencoder_transformer import AutoencoderTransformer
from utils.data_loader import load_data

def calculate_metrics(y_true, y_pred):
    y_true_np = y_true.numpy()  # 确保张量在 CPU 上
    y_pred_np = y_pred.detach().numpy()  # 确保张量在 CPU 上

    avg_relative_error = (abs(y_true_np - y_pred_np) / y_true_np).mean()
    pearson_corr, _ = pearsonr(y_true_np.flatten(), y_pred_np.flatten())
    mse = mean_squared_error(y_true_np, y_pred_np)

    y_true_class = (y_true_np > y_true_np.mean()).astype(int)
    y_pred_class = (y_pred_np > y_pred_np.mean()).astype(int)

    accuracy = accuracy_score(y_true_class, y_pred_class)
    precision = precision_score(y_true_class, y_pred_class, zero_division=0)
    recall = recall_score(y_true_class, y_true_class, zero_division=0)
    f1 = f1_score(y_true_class, y_pred_class, zero_division=0)

    return accuracy, precision, recall, f1, avg_relative_error, pearson_corr, mse

def plot_metrics(metrics, title):
    metric_names = ["Accuracy", "Precision", "Recall", "F1 Score", "Avg Relative Error", "Pearson Correlation", "MSE"]
    fig, ax = plt.subplots(3, 3, figsize=(18, 12))
    ax = ax.ravel()

    for i, metric in enumerate(metrics):
        ax[i].plot(metric, label=metric_names[i])
        ax[i].set_title(metric_names[i])
        ax[i].legend()

    plt.suptitle(title)
    plt.tight_layout()
    plt.show()

def main(args):
    # 加载数据
    X_train, X_test, y_train, y_test = load_data('data/423.txt', 'data/dar.txt')

    # 选择模型
    model = AutoencoderTransformer(input_dim=X_train.shape[1], encoding_dim=128, hidden_dim=128, output_dim=1)

    # 将数据转换为张量并确保它们在 CPU 上
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32).unsqueeze(-1)  # 添加最后一维以匹配输出

    # 训练模型并记录 loss
    loss_values = model.fit(X_train_tensor, y_train_tensor, epochs=args.epochs, lr=args.lr)

    # 预测
    model.eval()
    with torch.no_grad():
        X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
        y_pred_tensor = model.predict(X_test_tensor)

    # 计算指标
    accuracy, precision, recall, f1, avg_relative_error, pearson_corr, mse = calculate_metrics(y_test_tensor, y_pred_tensor)
    metrics = [[accuracy], [precision], [recall], [f1], [avg_relative_error], [pearson_corr], [mse]]

    # 输出结果
    print(f"Accuracy: {accuracy}")
    print(f"Precision: {precision}")
    print(f"Recall: {recall}")
    print(f"F1 Score: {f1}")
    print(f"Average Relative Error: {avg_relative_error}")
    print(f"Pearson Correlation: {pearson_corr}")
    print(f"MSE: {mse}")

    # 可视化损失
    if loss_values:
        plt.figure(figsize=(10, 5))
        plt.plot(loss_values, label='Training Loss')
        plt.title('Training Loss Over Epochs')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()
        plt.show()

    # 可视化指标
    plot_metrics(metrics, 'Model Performance Metrics')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train a model on genetic marker data")
    parser.add_argument('--model', type=str, required=True, help='Model type to use for training')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs to train the model')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate for the optimizer')
    args = parser.parse_args()
    main(args)
