from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt
import numpy as np
import random
from sklearn.manifold import TSNE
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from scipy.optimize import linear_sum_assignment
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.metrics import (rand_score, silhouette_score, calinski_harabasz_score, davies_bouldin_score,
                             adjusted_rand_score, adjusted_mutual_info_score,
                             homogeneity_score, completeness_score, v_measure_score,
                             fowlkes_mallows_score)
class KMediod:
    def __init__(self):
        self.k_num_center = None
        self.data = None
        self.distance_matrix = None
        self.labels = None

    def get_test_data(self):
        file_name = r"D:\program3\dataset\hepatitis.csv"
        with open(file_name, "r", encoding="utf-8") as f:
            lines = f.read().splitlines()
            lines = [line.lstrip('\ufeff') for line in lines]
            lineY = [line.strip().split(",")[-1] for line in lines]
            lineX = [line.strip().split(",")[:-1] for line in lines]
        Y = np.array(lineY).astype(np.int32)
        self.labels = Y
        self.k_num_center = len(np.unique(Y))
        X1 = np.array(lineX).astype(np.float32)
        X = MinMaxScaler().fit_transform(X1)
        self.data = X

    def read_distance_matrix(self):
        file_path = r"D:\program2\DataSet\dis\hepatitis_dis.csv"
        self.distance_matrix = np.loadtxt(file_path, delimiter=',')

    def sim_distance(self, vector1, vector2):
        indices1 = np.where((self.data == vector1).all(axis=1))[0][0]
        indices2 = np.where((self.data == vector2).all(axis=1))[0][0]
        return self.distance_matrix[indices1, indices2]

    @staticmethod
    def initialize_centers_kmeans_plus_plus(X, k):
        n_samples, n_features = X.shape
        centers = np.zeros((k, n_features))
        indices = np.zeros(k, dtype=int)
        indices[0] = np.random.choice(n_samples)
        centers[0] = X[indices[0]]
        for i in range(1, k):
            dist_sq = euclidean_distances(X, centers[:i], squared=True)
            min_dist_sq = np.min(dist_sq, axis=1)
            probs = min_dist_sq / np.sum(min_dist_sq)
            indices[i] = np.random.choice(n_samples, p=probs)
            centers[i] = X[indices[i]]
        return centers

    def run_k_medoids(self, func_of_dis, init_centroids_index):
        centroids = init_centroids_index
        print("初始化", self.k_num_center, "个中心点")
        for i in range(self.k_num_center):
            print(f"第{i}个中心点的索引是：{np.where((self.data == init_centroids_index[i]).all(axis=1))[0][0]}")
        print("开始迭代")
        sample_target = []
        if_stop = False
        a = 0
        while (not if_stop) and (a < 100):
            a += 1
            print("第", a, "次迭代")
            if_stop = True
            classify_points = [[centroid] for centroid in centroids]
            sample_target = []
            for sample in self.data:
                distances = [func_of_dis(sample, centroid) for centroid in centroids]
                cur_level = np.argmin(distances)
                sample_target.append(cur_level)
                classify_points[cur_level].append(sample)
            for i in range(self.k_num_center):
                distances = [func_of_dis(point_1, centroids[i]) for point_1 in classify_points[i]]
                now_distances = sum(distances)
                for point in classify_points[i]:
                    distances = [func_of_dis(point_1, point) for point_1 in classify_points[i]]
                    new_distances = sum(distances)
                    if new_distances < now_distances:
                        now_distances = new_distances
                        centroids[i] = point
                        if_stop = False
                print(f"更新后第{i}个中心点的索引是：{np.where((self.data == centroids[i]).all(axis=1))[0][0]}")
            print("当前if_stop：", if_stop)
        print("结束")
        return sample_target

    def plot_tsne(self, predict):
        tsne = TSNE(n_components=2, random_state=0)
        data_2d = tsne.fit_transform(self.data)
        plt.figure(figsize=(10, 8))
        plt.scatter(data_2d[:, 0], data_2d[:, 1], c=predict, edgecolor='k', s=20)
        plt.xlabel('t-SNE Component 1')
        plt.ylabel('t-SNE Component 2')
        plt.show()

    @staticmethod
    def Acc(y_true, y_pred):
        y_true = y_true.astype(np.int64)
        assert len(y_pred) == len(y_true)
        D = max(max(y_pred), max(y_true)) + 1
        w = np.zeros((D, D), dtype=np.int64)
        for i in range(len(y_pred)):
            w[y_pred[i], y_true[i]] += 1
        ind = linear_sum_assignment(w.max() - w)
        ind = np.array(ind).T
        return sum([w[i, j] for i, j in ind]) * 1.0 / len(y_pred)

    @staticmethod
    def purity(labels_true, labels_pred):
        clusters = np.unique(labels_pred)
        labels_true = np.reshape(labels_true, (-1, 1))
        labels_pred = np.reshape(labels_pred, (-1, 1))
        count = []
        for c in clusters:
            idx = np.where(labels_pred == c)[0]
            labels_tmp = labels_true[idx, :].reshape(-1)
            # count.append(np.bincount(labels_tmp).max())
            labels_tmp = labels_tmp.astype(np.int64)
            count.append(np.bincount(labels_tmp).max())
        return np.sum(count) / labels_true.shape[0]

    @staticmethod
    def silhouette_score_from_distance_matrix(distance_matrix, labels):
        """
        使用自定义的距离矩阵计算轮廓系数。

        Parameters:
        distance_matrix (array-like of shape (n_samples, n_samples)): 距离矩阵，其中 distance_matrix[i, j] 是样本 i 和样本 j 之间的距离。
        labels (array-like of shape (n_samples,)): 聚类标签，包含每个样本所属的聚类标签。

        Returns:
        float: 轮廓系数的均值。
        """
        n_samples = len(labels)
        silhouette_scores = np.zeros(n_samples)

        for i in range(n_samples):
            # 计算样本 i 到同一聚类中所有其他样本的平均距离（a[i]）
            a_i = np.mean(distance_matrix[i, labels == labels[i]])

            # 计算样本 i 到最近聚类中所有样本的平均距离（b[i]）
            b_i = np.inf
            for label in np.unique(labels):
                if label != labels[i]:
                    avg_dist = np.mean(distance_matrix[i, labels == label])
                    if avg_dist < b_i:
                        b_i = avg_dist

            # 计算轮廓系数
            silhouette_scores[i] = (b_i - a_i) / max(a_i, b_i)

        # 返回轮廓系数的均值
        return np.mean(silhouette_scores)

    @staticmethod
    def calculate_all_clustering_metrics(data, true_labels, predict):
        metrics = {}
        try:
            metrics['calinski_harabasz_score'] = calinski_harabasz_score(data, predict)
            metrics['davies_bouldin_score'] = davies_bouldin_score(data, predict)
        except Exception as e:
            print(f"Error calculating internal metrics: {e}")
        try:
            metrics['adjusted_rand_score'] = adjusted_rand_score(true_labels, predict)
            metrics['rand_score'] = rand_score(true_labels, predict)
            metrics['adjusted_mutual_info_score'] = adjusted_mutual_info_score(true_labels, predict)
            metrics['homogeneity_score'] = homogeneity_score(true_labels, predict)
            metrics['completeness_score'] = completeness_score(true_labels, predict)
            metrics['v_measure_score'] = v_measure_score(true_labels, predict)
            metrics['fowlkes_mallows_score'] = fowlkes_mallows_score(true_labels, predict)
        except Exception as e:
            print(f"Error calculating external metrics: {e}")
        return metrics

    def run(self):
        self.get_test_data()
        self.read_distance_matrix()
        all_metrics = []
        all_predicts = []
        all_acc = []
        all_purity = []
        all_SC = []
        max_acc = 0
        max_sc = 0
        best_predict = None
        max_metrics = {}  # 存储越大越好的指标的最大值
        min_metrics = {}  # 存储越小越好的指标的最小值
        max_purity = 0  # 初始化最大纯度值
        for iteration in range(20):
            Centers = KMediod.initialize_centers_kmeans_plus_plus(self.data, self.k_num_center)
            predict = self.run_k_medoids(self.sim_distance, Centers)
            metrics = KMediod.calculate_all_clustering_metrics(self.data, self.labels, predict)
            all_metrics.append(metrics)
            all_predicts.append(predict)
            acc = KMediod.Acc(self.labels, predict)
            purity = KMediod.purity(self.labels, predict)
            sc = KMediod.silhouette_score_from_distance_matrix(self.distance_matrix,predict)
            all_acc.append(acc)
            all_purity.append(purity)
            all_SC.append(sc)
            if acc > max_acc:
                max_acc = acc
                best_predict = predict
            if purity > max_purity:  # 如果当前纯度值大于最大纯度值，则更新最大纯度值
                max_purity = purity
            if sc  > max_sc:  # 如果当前纯度值大于最大纯度值，则更新最大纯度值
                max_sc = sc


            # 更新每个指标的最优值
            for key in metrics.keys():
                if key in ['calinski_harabasz_score', 'adjusted_rand_score', 'rand_score',
                           'adjusted_mutual_info_score', 'homogeneity_score', 'completeness_score', 'v_measure_score',
                           'fowlkes_mallows_score']:
                    # 越大越好的指标
                    if key not in max_metrics:
                        max_metrics[key] = metrics[key]
                    else:
                        max_metrics[key] = max(max_metrics[key], metrics[key])
                elif key in ['davies_bouldin_score']:
                    # 越小越好的指标
                    if key not in min_metrics:
                        min_metrics[key] = metrics[key]
                    else:
                        min_metrics[key] = min(min_metrics[key], metrics[key])

            print(f"循环次数：{iteration + 1}")  # 打印当前的迭代次数

        # import pandas as pd
        #
        # for iteration in range(100):
        #     Centers = KMediod.initialize_centers_kmeans_plus_plus(self.data, self.k_num_center)
        #     predict = self.run_k_medoids(self.sim_distance, Centers)
        #     metrics = KMediod.calculate_all_clustering_metrics(self.data, self.labels, predict)
        #     all_metrics.append(metrics)
        #     all_predicts.append(predict)
        #     acc = KMediod.Acc(self.labels, predict)
        #     purity = KMediod.purity(self.labels, predict)
        #     sc = KMediod.silhouette_score_from_distance_matrix(self.distance_matrix, predict)
        #     all_acc.append(acc)
        #     all_purity.append(purity)
        #     all_SC.append(sc)
        #     if acc > max_acc:
        #         max_acc = acc
        #         best_predict = predict
        #     if purity > max_purity:
        #         max_purity = purity
        #     if sc > max_sc:
        #         max_sc = sc

        # Combine the original data and best_predict into a DataFrame
        data_with_predictions = pd.DataFrame(self.data, columns=[f'feature_{i + 1}' for i in range(self.data.shape[1])])
        data_with_predictions['best_predict'] = best_predict

        # Save the DataFrame to a file
        data_with_predictions.to_csv(r"D:\program3\对比结果\LMKM\RE\hepatitis.csv", index=False,header=False)


        # 创建一个 DataFrame 来存储所有的指标，acc 和 purity
        df = pd.DataFrame(all_metrics)
        df['acc'] = all_acc
        df['purity'] = all_purity
        df['SC'] = all_SC
        # 保存 DataFrame 为 Excel 文件
        df.to_excel(r"D:\program3\对比结果\LMKM\IN\hepatitis.xlsx", index=False)

        # 计算所有指标的平均值
        avg_metrics = {}
        for key in all_metrics[0].keys():
            avg_metrics[key] = np.mean([metrics[key] for metrics in all_metrics])

        # print("平均聚类指标：", avg_metrics)
        print("最优聚类指标（越大越好）：", max_metrics)  # 打印越大越好的指标的最优值
        print("最优聚类指标（越小越好）：", min_metrics)  # 打印越小越好的指标的最优值
        # print("平均准确率：", np.mean(all_acc))
        # print("平均纯度：", np.mean(all_purity))
        print("最大准确率：", max_acc)
        #print("所有的纯度：", all_purity)
        print("最大纯度：", max_purity)  # 打印最大纯度
        print("最大轮廓系数：", max_sc)  # 打印最大纯度
        #输出 all_metrics，all_acc 和 all_purity
        #print("所有的聚类指标：", all_metrics)
        #print("所有的准确率：", all_acc)
        # 绘制具有最大准确率的聚类结果的散点图
        self.plot_tsne(best_predict)

test = KMediod()
test.run()