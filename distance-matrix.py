import numpy as np
import math
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from scipy.spatial.distance import pdist, squareform
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE


#####################################################################################################################
# 定义Pal的模糊熵
def pal_entropy(A):
    entropy = np.sum(A * np.exp(1 - A))
    n = A.size  # 集合中元素的数量
    max_entropy = n  # 最大可能熵值
    normalized_entropy = entropy / max_entropy  # 归一化到[0, 1]
    return normalized_entropy
# 定义De Luca和Termini模糊熵
def de_luca_termini_entropy(A):
    A = np.clip(A, 1e-10, 1 - 1e-10)  # 将A的值限制在[1e-10, 1 - 1e-10]之间
    entropy = np.sum(A * np.log(A + 1e-10) + (1 - A) * np.log(1 - A + 1e-10))
    n = A.size  # 集合中元素的数量
    normalized_entropy = -entropy / (n * np.log(2))  # 归一化到[0, 1]
    return normalized_entropy
# 定义Liang和Shi模糊熵athba
def liang_shi_entropy(A):
    A = np.clip(A, 1e-10, 1 - 1e-10)  # 将A的值限制在[1e-10, 1 - 1e-10]之间
    entropy = -np.sum(A * np.log(A + 1e-10))
    n = A.size  # 集合中元素的数量
    normalized_entropy = entropy / (n * np.log(2))  # 归一化到[0, 1]
    return normalized_entropy
######################################################################################################################
#读取数据集
file_name = r"D:\program2\DataSet\Gaussian\post-operative\post-operative_10.csv"
# 打开文件并读取内容
with open(file_name, "r", encoding="utf-8") as f:
    # 读取文件内容并按行分割
    lines = f.read().splitlines()
    # 删除 BOM 字符
    # lines = [line.lstrip('\ufeff') for line in lines]
    # 从每行数据中提取最后一列（标签）
    lineY = [line.strip().split(",")[-1] for line in lines]
    # 从每行数据中提取除最后一列外的所有列（特征）
    lineX = [line.strip().split(",")[:-1] for line in lines]
# 将标签列表转换为 NumPy 数组，并指定数据类型为 int32
# Y = np.array(lineY).astype(np.int32)
Y = np.array(lineY).astype(np.float32).astype(np.int32)
# 将特征列表转换为 NumPy 数组，并指定数据类型为 float32
X = np.array(lineX).astype(np.float32)
# 将X中的？替换为
# 对特征数据进行归一化处理
# X = MinMaxScaler().fit_transform(X)
data = X

#测试
# 定义表格数据
# X = [
#     [0.7237, 0.1316, 0.1937, 0.4123, 0.1787],
#     [0.0055, 0.5674, 0.3221, 0.0476, 0.1744],
#     [0.6202, 0.8845, 0.0409, 0.9213, 0.4763],
#     [0.9237, 0.6192, 0.5903, 0.0444, 0.2507],
#     [0.9972, 0.3069, 0.4239, 0.2168, 0.8349],
#     [0.0752, 0.2252, 0.3877, 0.5941, 0.1152],
#     [0.2169, 0.1756, 0.4396, 0.5411, 0.5803]
# ]
#
# # 转换为 numpy 数组
# data = np.array(X)
# Y = np.array([0, 1, 0, 1, 0, 1, 0])



#############################################################################################################
'''计算差异矩阵'''
difference = data[:, None, :] - data[None, :, :]

'''优势域度矩阵'''
# 如果差异矩阵中的元素大于0.5或小于-0.5，则将差异放大为1
difference_matrix = np.where(np.logical_or(difference > 0.5, difference < -0.5), 1, difference)
# 将difference_matrix中的值都取绝对值
difference_matrix = np.abs(difference_matrix)

'''计算最大值和最小值，使用最大值和最小值对[-0.5，0.5]之间的数值进行归一化'''
def find_max_min_values(difference_matrix):
    max_values = []
    min_values = []
    # 遍历difference_matrix的第一维度
    for matrix in difference_matrix:
        # 创建一个mask，将值为1的元素设为False
        mask = np.logical_and(matrix != 0, matrix != 1)
        # 使用mask找出除1之外的最大值和最小值
        max_value = np.max(matrix[mask])
        min_value = np.min(matrix[mask])
        # 将最大值和最小值添加到列表中
        max_values.append(max_value)
        min_values.append(min_value)
    return max_values, min_values
# 使用difference_matrix调用函数
max_values, min_values = find_max_min_values(difference_matrix)

'''归一化矩阵'''
def normalize_matrix(difference_matrix, max_values, min_values):
    normalized_matrices = []
    # 遍历difference_matrix的第一维度
    for idx, matrix in enumerate(difference_matrix):
        # 创建一个mask，将值为0或1的元素设为False
        mask = np.logical_and(matrix != 0, matrix != 1)
        # 使用mask和对应的最大值和最小值对矩阵中的元素进行最大最小归一化
        # normalized_matrix = np.where(mask, (matrix - min_values[idx]) / (max_values[idx] - min_values[idx]), matrix)
        epsilon = 1e-10  # 定义一个小的常数
        normalized_matrix = np.where(mask, (matrix - min_values[idx]) / (max_values[idx] - min_values[idx] + epsilon),matrix)
        normalized_matrices.append(normalized_matrix)
    return np.array(normalized_matrices)
# 使用difference_matrix, max_values和min_values调用函数
normalized_difference_matrix = normalize_matrix(difference_matrix, max_values, min_values)

######################################################################################################################
'''单属性差异矩阵(normalized_difference_matrix)'''
# 初始化一个空的三维列表，用于存储每一列的列向量
columns = [[] for _ in range(normalized_difference_matrix.shape[2])]
# 遍历difference_matrix的每一张矩阵
for i in range(normalized_difference_matrix.shape[0]):
    # 遍历每一张矩阵的每一列
    for j in range(normalized_difference_matrix.shape[2]):
        # 提取列向量并添加到对应的二维列表中
        columns[j].append(normalized_difference_matrix[i, :, j][:, None])
# 将每个二维列表转换为NumPy数组，并将所有的NumPy数组堆叠在一起，形成三维的single_attribute_difference_matrix
single_attribute_difference_matrix = np.abs(np.array([np.hstack(column) for column in columns]))

########################################################################################################################
'''计算属性阈值和全局阈值'''
'''梯度下降算法'''
def entropy(matrix):
    values, counts = np.unique(matrix, return_counts=True)
    probabilities = counts / np.sum(counts)
    entropy = -np.sum(probabilities * np.log2(probabilities))
    return entropy

def loss_function(alpha, beta, matrix):
    A = matrix.copy()
    A = np.where(A < alpha, 0, A)
    A = np.where(A > beta, 1, A)
    loss = entropy(A)
    return loss

def gradient(alpha, beta, matrix):
    epsilon = 1e-5
    grad_alpha = (loss_function(alpha + epsilon, beta, matrix) - loss_function(alpha, beta, matrix)) / epsilon
    grad_beta = (loss_function(alpha, beta + epsilon, matrix) - loss_function(alpha, beta, matrix)) / epsilon
    return grad_alpha, grad_beta

def gradient_descent(matrix, learning_rate, num_iterations, alpha_range, beta_range):
    best_loss = float('inf')
    best_alpha = None
    best_beta = None

    for k in range(5):  # 尝试10次随机初始化
        alpha = np.random.uniform(alpha_range[0], alpha_range[1])
        beta = np.random.uniform(beta_range[0], beta_range[1])
        # 打印第k次初始化的alpha和beta
        print("第", k, "次初始化的alpha和beta：", alpha, beta)

        for i in range(num_iterations):
            grad_alpha, grad_beta = gradient(alpha, beta, matrix)
            alpha -= learning_rate * grad_alpha
            beta -= learning_rate * grad_beta

            alpha = np.clip(alpha, alpha_range[0], alpha_range[1])
            beta = np.clip(beta, beta_range[0], beta_range[1])

            loss = loss_function(alpha, beta, matrix)
            # 打印第k次初始化的alpha和beta的第i次迭代的损失值
            print("第", k, "次初始化的alpha和beta的第", i, "次迭代的损失值：", loss)
            if loss < best_loss:
                best_loss = loss
                best_alpha = alpha
                best_beta = beta

            if best_loss < 1e-5:  # 如果找到足够小的损失，提前停止迭代
                break

        if best_loss < 1e-5:  # 如果找到足够小的损失，提前停止迭代
            break

    return best_alpha, best_beta

'''调用gradient_descent，计算属性阈值'''
optimal_alphas = []
optimal_betas = []
for index, matrix in enumerate(single_attribute_difference_matrix):
    print("矩阵编号：", index)
    learning_rate = 0.001
    num_iterations = 50
    alpha_range = (0.1, 0.49)
    beta_range = (0.51, 0.99)
    best_alpha, best_beta = gradient_descent(matrix, learning_rate, num_iterations, alpha_range, beta_range)
    optimal_alphas.append(best_alpha)
    optimal_betas.append(best_beta)

'''使用阈值修改单属性差异矩阵 '''
# 初始化single_attribute_shadow_matrix为与difference_matrix具有相同形状的零矩阵
modified_single_attribute_shadow_matrix = np.zeros_like(single_attribute_difference_matrix)
# 遍历difference_matrix，final_alpha和final_beta
for i, (alpha, beta) in enumerate(zip(optimal_alphas, optimal_betas)):
    # 如果difference_matrix中的值大于等于alpha，则把值修改为1
    modified_single_attribute_shadow_matrix[i] = np.where(single_attribute_difference_matrix[i] > beta, 1, single_attribute_difference_matrix[i])
    # 如果difference_matrix中的值大于等于beta且小于alpha，则值不变
    # single_attribute_shadow_matrix[i] = np.where((difference_matrix[i] >= alpha) & (difference_matrix[i] < beta), difference_matrix[i], single_attribute_shadow_matrix[i])
    # 如果difference_matrix中的值小于beta，则值修改为0
    modified_single_attribute_shadow_matrix[i] = np.where(single_attribute_difference_matrix[i] < alpha, 0, modified_single_attribute_shadow_matrix[i])

'''单属性阴影域度矩阵'''
# 获取矩阵的维度
num_matrices, rows, cols = modified_single_attribute_shadow_matrix.shape
# 初始化结果矩阵
single_attribute_shadow_matrix = np.zeros((cols, rows, num_matrices))
# 提取每一列并重新组合
for col in range(cols):
    for matrix_idx in range(num_matrices):
        single_attribute_shadow_matrix[col, :, matrix_idx] = modified_single_attribute_shadow_matrix[matrix_idx, :, col]


'''单属性阴影域度关系'''
# 计算single_attribute_shadow_matrix中每个矩阵的每一行的和
shadow_norm = np.sum(single_attribute_shadow_matrix, axis=2)
# 计算difference_matrix中每个矩阵的每一行元素的绝对值的和
difference_norm = np.sum(np.abs(difference), axis=2)
# 计算阴影域关系
single_attribute_shadow_relation = shadow_norm / (difference_norm + 1e-10)
# single_attribute_shadow_relation1 = difference_norm / (shadow_norm + 1e-10)
#对single_attribute_shadow_relation进行归一化
single_attribute_shadow_relation = (single_attribute_shadow_relation - np.min(single_attribute_shadow_relation)) / (np.max(single_attribute_shadow_relation) - np.min(single_attribute_shadow_relation))
# single_attribute_shadow_relation1 = (single_attribute_shadow_relation1 - np.min(single_attribute_shadow_relation1)) / (np.max(single_attribute_shadow_relation1) - np.min(single_attribute_shadow_relation1))

'''计算最优的alpha和beta'''
# 计算optimal_alphas和optimal_betas的平均值，作为最终的alpha和beta
final_alpha = np.mean(optimal_alphas)
final_beta = np.mean(optimal_betas)
# print("最终的alpha值：", final_alpha)
# print("最终的beta值：", final_beta)

# 初始化multi_attribute_shadow_matrix为shadow_relation
multi_attribute_shadow_matrix = single_attribute_shadow_relation.copy()
# 如果multi_attribute_shadow_matrix中的值大于等于alpha，则把值修改为1
multi_attribute_shadow_matrix = np.where(multi_attribute_shadow_matrix > final_beta, 1, multi_attribute_shadow_matrix)
multi_attribute_shadow_matrix = np.where(multi_attribute_shadow_matrix < final_alpha, 0, multi_attribute_shadow_matrix)
################################################################################################################################
'''相似度矩阵'''
def custom_distance(u, v):
    a = np.minimum(u, v)
    b = np.maximum(u, v)
    difC = np.sum(a)
    difD = np.sum(b)
    diff = difC / (difD + 1e-10)
    # distance = diff
    distance = 1 / (diff + 1e-10)
    # distance = 1 - diff
    return distance
# 计算距离向量
distance_vector = pdist(multi_attribute_shadow_matrix, metric=custom_distance)
# 将距离向量转换为距离矩阵
distance_matrix = squareform(distance_vector)
###################################################################
'''保存距离矩阵'''
# 分割文件路径，取最后一个元素，得到文件名和扩展名
file_name_with_extension = file_name.split('\\')[-1]
# 分割文件名，去掉扩展名
file_name_without_extension = file_name_with_extension.split('.')[0]
# 将"_dis"添加到文件名的末尾
new_file_name ="D:\\program2\\DataSet\\Gaussian-dis\\post-operative\\" + file_name_without_extension + "_dis.csv"
np.savetxt(new_file_name, distance_matrix, delimiter=',')




