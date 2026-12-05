import tensorflow as tf

(X_train, y_train), (X_test, y_test) = (
    tf.keras.datasets.boston_housing.load_data()
)

print("训练集形状：", X_train.shape)
print("测试集形状：", X_test.shape)
print("第一条训练样本的特征：", X_train[0])
print("对应的房价中位数（千美元）：", y_train[0])