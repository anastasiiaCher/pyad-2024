import numpy as np
import scipy as sc


def matrix_multiplication(matrix_a, matrix_b):
    """
    Функция для перемножения двух матриц с помощью списков и циклов.
    Возвращает новую матрицу в формате списка.
    """
    if len(matrix_a[0]) != len(matrix_b):
        raise ValueError("Несовпадение размера")

    result = [[0 for _ in range(len(matrix_b[0]))] for _ in range(len(matrix_a))]

    for i in range(len(matrix_a)):
        for j in range(len(matrix_b[0])):
            for k in range(len(matrix_b)):
                result[i][j] += matrix_a[i][k] * matrix_b[k][j]

    return result


def functions(a_1, a_2):
    """
        Находит точки экстремума двух функций и проверяет, есть ли у них общие решения.

        Параметры:
        a_1, a_2 - строки, содержащие коэффициенты функций в формате 'a b c' (через пробел).

        Возвращает:
        Список координат общих решений или None, если решений бесконечно много.
        """
    a1, b1, c1 = map(float, a_1.split())
    a2, b2, c2 = map(float, a_2.split())

    a = a1 - a2
    b = b1 - b2
    c = c1 - c2

    if a == 0 and b == 0 and c == 0:
        # Все коэффициенты равны 0 -> бесконечно много решений
        return None
    elif a == 0 and b == 0:
        # Нет решений
        return []
    elif a == 0:
        x = -c / b
        return [(x, a1 * x ** 2 + b1 * x + c1)]
    else:
        discriminant = b ** 2 - 4 * a * c
        if discriminant < 0:
            return []
        elif discriminant == 0:
            x = -b / (2 * a)
            return [(x, a1 * x ** 2 + b1 * x + c1)]
        else:
            x1 = (-b + discriminant ** 0.5) / (2 * a)
            x2 = (-b - discriminant ** 0.5) / (2 * a)
            return [
                (x1, a1 * x1 ** 2 + b1 * x1 + c1),
                (x2, a1 * x2 ** 2 + b1 * x2 + c1)
            ]


def skew(x):
    """
    Задание 3. Функция для расчета коэффициента асимметрии.
    Необходимо вернуть значение коэффициента асимметрии, округленное до 2 знаков после запятой.
    """
    n = len(x)
    mean_x = sum(x) / n
    variance = sum((xi - mean_x) ** 2 for xi in x) / n
    std_x = variance ** 0.5
    skewness = sum((xi - mean_x) ** 3 for xi in x) / (n * std_x ** 3)
    return round(skewness, 2)


def kurtosis(x):
    """
    Задание 3. Функция для расчета коэффициента эксцесса.
    Необходимо вернуть значение коэффициента эксцесса, округленное до 2 знаков после запятой.
    """
    n = len(x)
    mean_x = sum(x) / n
    variance = sum((xi - mean_x) ** 2 for xi in x) / n
    std_x = variance ** 0.5
    kurt = sum((xi - mean_x) ** 4 for xi in x) / (n * std_x ** 4)
    excess_kurtosis = kurt - 3
    return round(excess_kurtosis, 2)
