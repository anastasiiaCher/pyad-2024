import numpy as np
import scipy as sc


def matrix_multiplication(matrix_a, matrix_b):
    """
    Задание 1. Функция для перемножения матриц с помощью списков и циклов.
    Вернуть нужно матрицу в формате списка.
    """

    matrix_1 = np.array(matrix_a)
    matrix_2 = np.array(matrix_b)

    if matrix_1.shape[1] != matrix_2.shape[0]:
        raise ValueError

    result = np.zeros((matrix_1.shape[0], matrix_2.shape[1]))

    for i in range(matrix_1.shape[0]):
        for j in range(matrix_2.shape[1]):
            for k in range(matrix_1.shape[1]):
                result[i][j] += matrix_1[i][k] * matrix_2[k][j]

    return result.tolist()


def functions(a_1, a_2):
    """
    Задание 2. На вход поступает две строки, содержащие коэффициенты двух функций.
    Необходимо найти точки экстремума функции и определить, есть ли у функций общие решения.
    Вернуть нужно координаты найденных решения списком, если они есть. None, если их бесконечно много.
    """


    a_1 = list(map(int, a_1.split()))
    a_2 = list(map(int, a_2.split()))

    if a_1 == a_2:
        return None

    def f(x, index):
        return index[0] * x ** 2 + index[1] * x + index[2]

    a, b, c = a_1[0] - a_2[0], a_1[1] - a_2[1], a_1[2] - a_2[2]

    if a == 0:
        if b != 0:
            root = -c / b
            return [(root, f(root, a_1))]
        return []

    if (D := b ** 2 - 4 * a * c) < 0:
        return []

    root1 = (-b + D ** 0.5) / (2 * a)
    root2 = (-b - D ** 0.5) / (2 * a)

    return [
        (root1, f(root1, a_1))
    ] if D == 0 else [
        (root1, f(root1, a_1)),
        (root2, f(root2, a_2))
    ]


def skew(x):
    """
    Задание 3. Функция для расчета коэффициента асимметрии.
    Необходимо вернуть значение коэффициента асимметрии, округленное до 2 знаков после запятой.
    """

    x = np.array(x)
    n = len(x)

    mean = np.mean(x)
    std = np.std(x)

    skew = np.sum((x - mean) ** 3) / (n * std ** 3)

    return round(skew, 2)


def kurtosis(x):
    """
    Задание 3. Функция для расчета коэффициента эксцесса.
    Необходимо вернуть значение коэффициента эксцесса, округленное до 2 знаков после запятой.
    """

    x = np.array(x)
    n = len(x)

    mean = np.mean(x)
    std = np.std(x)

    kurtosis = np.sum((x - mean) ** 4) / (n * std ** 4) - 3
    return round(kurtosis, 2)
