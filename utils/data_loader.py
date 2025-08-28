import pandas as pd
from sklearn.model_selection import train_test_split


def load_data(X_path, y_path):
    print(f"Loading X from {X_path}")
    try:
        # 读取数据
        X = pd.read_csv(X_path, sep='\t', encoding='utf-8', low_memory=False)
        print("X loaded successfully.")
    except Exception as e:
        print(f"Error loading X: {e}")
        raise

    print(f"Loading y from {y_path}")
    try:
        # 读取目标变量
        y = pd.read_csv(y_path, sep='\t', encoding='utf-8', low_memory=False)
        print("y loaded successfully.")
    except Exception as e:
        print(f"Error loading y: {e}")
        raise

    # 确保 X 和 y 是数值型
    X = X.select_dtypes(include=['float64', 'int64'])

    # 处理 y，确保 y 是一维数组并且是数值型
    if y.shape[1] > 1:
        print("Warning: y has multiple columns, selecting the first column.")
    y = y.iloc[:, 0].values  # 选择第一列作为目标变量
    y = y.astype(float)  # 确保 y 是浮点数类型

    # 处理缺失值
    X.fillna(0, inplace=True)  # 填充缺失值为0，也可以选择其他处理方式
    y = y[~np.isnan(y)]  # 删除 y 中的缺失值（如果有的话）
    X = X[y.index]  # 确保 X 和 y 的行数一致

    # 按 80% 的比例划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(X.values, y, test_size=0.2, random_state=42)

    return X_train, X_test, y_train, y_test
