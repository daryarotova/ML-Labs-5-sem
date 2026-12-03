import numpy as np
from collections import Counter


def find_best_split(feature_vector, target_vector):
    """
    Под критерием Джини здесь подразумевается следующая функция:
    $$Q(R) = -\frac {|R_l|}{|R|}H(R_l) -\frac {|R_r|}{|R|}H(R_r)$$,
    $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
     $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.

    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух сосдених (при сортировке) значений признака
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)

    :param feature_vector: вещественнозначный вектор значений признака
    :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)

    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """

    feature_vector = np.asarray(feature_vector, dtype=float)
    target_vector = np.asarray(target_vector, dtype=float)

    order = np.argsort(feature_vector)
    feature_sorted = feature_vector[order]
    target_sorted = target_vector[order]

    split_positions = np.flatnonzero(feature_sorted[:-1] != feature_sorted[1:])
    thresholds = (feature_sorted[split_positions] + feature_sorted[split_positions + 1]) / 2

    left_sizes = split_positions + 1
    right_sizes = len(feature_sorted) - left_sizes

    left_ones = np.cumsum(target_sorted)[split_positions]
    right_ones = target_sorted.sum() - left_ones

    part_1_left = left_ones / left_sizes
    part_1_right = right_ones / right_sizes

    H_left = 1.0 - part_1_left ** 2 - (1 - part_1_left) ** 2
    H_right = 1.0 - part_1_right ** 2 - (1 - part_1_right) ** 2
    ginis = - (left_sizes / len(feature_sorted)) * H_left - (right_sizes / len(feature_sorted)) * H_right

    best_index = np.argmax(ginis)
    threshold_best = thresholds[best_index]
    gini_best = ginis[best_index]

    return thresholds, ginis, threshold_best, gini_best


class DecisionTree:
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self._tree = {}
        self._feature_types = feature_types
        self._max_depth = max_depth
        self._min_samples_split = min_samples_split
        self._min_samples_leaf = min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node, depth=0, min_split=2, min_leaf=1):
        node["type"] = "terminal"
        node["class"] = Counter(sub_y).most_common(1)[0][0]

        is_pure = np.all(sub_y == sub_y[0])
        depth_limit = self._max_depth is not None and depth >= self._max_depth
        too_small = len(sub_y) < max(min_split, 2 * min_leaf)
        if is_pure or depth_limit or too_small:
            return

        feature_best, threshold_best, gini_best, split_best = None, None, None, None

        for feature in range(sub_X.shape[1]):
            feature_type = self._feature_types[feature]

            if feature_type == "real":
                feature_vector = sub_X[:, feature]

            elif feature_type == "categorical":
                counts = Counter(sub_X[:, feature])
                clicks = Counter(sub_X[sub_y == 1, feature])

                ratio = {
                    category: clicks[category] / count
                    for category, count in counts.items()
                }
                sorted_categories = [
                    category
                    for category, _ in sorted(ratio.items(), key=lambda item: item[1])
                ]

                categories_map = {
                    category: index
                    for index, category in enumerate(sorted_categories)
                }

                feature_vector = np.array(
                    [categories_map[value] for value in sub_X[:, feature]]
                )
        
            else:
                raise ValueError("There is unknown feature type")
            
            if np.unique(feature_vector).size < 2:
                continue

            thresholds, ginis, _, _ = find_best_split(feature_vector, sub_y)
            sorted_feature = np.sort(feature_vector)
            left_sizes = np.searchsorted(sorted_feature, thresholds, side="left")
            right_sizes = len(sub_y) - left_sizes

            valid = (left_sizes >= min_leaf) & (right_sizes >= min_leaf)
            if not np.any(valid):
                continue

            valid_thresholds = thresholds[valid]
            valid_ginis = ginis[valid]

            best_index = np.argmax(valid_ginis)
            threshold = valid_thresholds[best_index]
            gini = valid_ginis[best_index]

            if gini_best is None or gini > gini_best:
                feature_best = feature
                gini_best = gini
                split_best = feature_vector < threshold

                if feature_type == "real":
                    threshold_best = threshold
                else:
                    threshold_best = [
                        category
                        for category, rank in categories_map.items()
                        if rank < threshold
                    ]

        if feature_best is None:
            return

        node["type"] = "nonterminal"
        node["feature_split"] = feature_best

        if self._feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        else:
            node["categories_split"] = threshold_best

        node["left_child"] = {}
        node["right_child"] = {}

        self._fit_node(sub_X[split_best], sub_y[split_best], node["left_child"], depth + 1, min_split, min_leaf)
        self._fit_node(sub_X[np.logical_not(split_best)], sub_y[np.logical_not(split_best)], node["right_child"], depth + 1, min_split, min_leaf)

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            return node["class"]

        feature = node["feature_split"]
        feature_type = self._feature_types[feature]

        if feature_type == "real":
            if x[feature] < node["threshold"]:
                return self._predict_node(x, node["left_child"])

            return self._predict_node(x, node["right_child"])

        if feature_type == "categorical":
            if x[feature] in node["categories_split"]:
                return self._predict_node(x, node["left_child"])

            return self._predict_node(x, node["right_child"])

        raise ValueError("There is unknown feature type")

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)

        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must be a non‑empty two‑dimensional array")
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y must be one‑dimensional and match the length of X")
        if len(self._feature_types) != X.shape[1]:
            raise ValueError("Need to specify the type for each feature")
        if not np.isin(y, [0, 1]).all():
            raise ValueError("Class labels must be 0 or 1")

        min_split = 2 if self._min_samples_split is None else self._min_samples_split
        min_leaf = 1 if self._min_samples_leaf is None else self._min_samples_leaf

        self._tree = {}
        self._fit_node(X, y, self._tree, 0, min_split, min_leaf)

        return self

    def predict(self, X):
        if not self._tree:
            raise ValueError("First, train the tree using the fit method")

        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != len(self._feature_types):
            raise ValueError("X must be two‑dimensional and contain the required number of features")

        return np.array([self._predict_node(x, self._tree) for x in X])
