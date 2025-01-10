import numpy as np

def matrix_multiplication(matrix_a, matrix_b):
    """
    Перемножение матриц через списки и циклы.
    """
    m = len(matrix_a)
    n = len(matrix_a[0])
    p = len(matrix_b[0])

    if n != len(matrix_b):
        raise ValueError("Невозможно умножить: количество столбцов первой матрицы не равно количеству строк второй.")

    result = [[0 for _ in range(p)] for _ in range(m)]

    for i in range(m):
        for j in range(p):
            for k in range(n):
                result[i][j] += matrix_a[i][k] * matrix_b[k][j]

    return result


def functions(a_1, a_2):
    """
    Поиск точек экстремума и общих решений для функций вида ax^2 + bx + c.
    """
    def solve_quadratic(a, b, c):
        # Решение квадратного уравнения
        D = b**2 - 4*a*c
        if D < 0:
            return []  # Нет решений
        elif D == 0:
            return [-b / (2*a)]  # Одно решение
        else:
            x1 = (-b + np.sqrt(D)) / (2*a)
            x2 = (-b - np.sqrt(D)) / (2*a)
            return [x1, x2]

    # Коэффициенты для первой функции
    a1, b1, c1 = a_1
    a2, b2, c2 = a_2

    # Точки экстремума: x = -b / (2a)
    extremum_1 = -b1 / (2*a1)
    extremum_2 = -b2 / (2*a2)

    # Проверка общих решений (равенство функций)
    solutions = solve_quadratic(a1 - a2, b1 - b2, c1 - c2)

    return [extremum_1, extremum_2, solutions]


def skew(x):
    """
    Расчет коэффициента асимметрии.
    """
    n = len(x)
    mean = sum(x) / n
    stddev = (sum((xi - mean) ** 2 for xi in x) / (n - 1)) ** 0.5
    skewness = (sum((xi - mean) ** 3 for xi in x) * n) / ((n - 1) * (n - 2) * stddev**3)
    return round(skewness, 2)


def kurtosis(x):
    """
    Расчет коэффициента эксцесса.
    """
    n = len(x)
    mean = sum(x) / n
    stddev = (sum((xi - mean) ** 2 for xi in x) / (n - 1)) ** 0.5
    kurtosis_value = ((sum((xi - mean) ** 4 for xi in x) * n * (n + 1)) / 
                      ((n - 1) * (n - 2) * (n - 3) * stddev**4)) - (3 * (n - 1)**2) / ((n - 2) * (n - 3))
    return round(kurtosis_value, 2)
