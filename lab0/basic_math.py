import numpy as np
import scipy as sc


def matrix_multiplication(matrix_a, matrix_b):
    """
    Задание 1. Функция для перемножения матриц с помощью списков и циклов.
    Вернуть нужно матрицу в формате списка.
    """
    heigth_a = len(matrix_a)
    heigth_b = len(matrix_b)
    width_a = len(matrix_a[0])
    width_b = len(matrix_b[0])

    if width_a != heigth_b:
        raise ValueError()

    c = [[0] * width_b for i in range(heigth_a)]

    for i in range(heigth_a):
        for j in range(width_b):
            for h in range(width_a):
                c[i][j] += matrix_a[i][h] * matrix_b[h][j]
    return c


def functions(a_1, a_2):
    """
    Задание 2. На вход поступает две строки, содержащие коэффициенты двух функций.
    Необходимо найти точки экстремума функции и определить, есть ли у функций общие решения.
    Вернуть нужно координаты найденных решения списком, если они есть. None, если их бесконечно много.
    """
    a11, a12, a13 = map(float, a_1.split())
    a21, a22, a23 = map(float, a_2.split())

    delta_a2 = a11 - a21
    delta_a1 = a12 - a22
    delta_a0 = a13 - a23

    if delta_a2 == 0 and delta_a1 == 0 and delta_a0 == 0:
        return None

    if delta_a2 == 0:
        if delta_a1 == 0:
            return []
        else:
            root = -delta_a0 / delta_a1
            return [(round(root), round(a11 * root ** 2 + a12 * root + a13))]

    discriminant = delta_a1 ** 2 - 4 * delta_a2 * delta_a0

    if discriminant < 0:
        return []

    elif discriminant == 0:
        root = -delta_a1 / (2 * delta_a2)
        return [(round(root), round(a11 * root ** 2 + a12 * root + a13))]

    else:
        root1 = (-delta_a1 + np.sqrt(discriminant)) / (2 * delta_a2)
        root2 = (-delta_a1 - np.sqrt(discriminant)) / (2 * delta_a2)
        return [(round(root1), round(a11 * root1 ** 2 + a12 * root1 + a13)),
                (round(root2), round(a11 * root2 ** 2 + a12 * root2 + a13))]


def moment(v, n):

  x = sum(v)/len(v)

  s = 0
  for i in range(len(v)):
    s += (v[i] - x)**n

  m = s/len(v)

  return m


def skew(x):
    """
    Задание 3. Функция для расчета коэффициента асимметрии.
    Необходимо вернуть значение коэффициента асимметрии, округленное до 2 знаков после запятой.
    """

    asim = moment(x, 3) / moment(x, 2) ** (1.5)

    return round(asim, 2)


def kurtosis(x):
    """
    Задание 3. Функция для расчета коэффициента эксцесса.
    Необходимо вернуть значение коэффициента эксцесса, округленное до 2 знаков после запятой.
    """

    ex = moment(x, 4) / moment(x, 2) ** (2) - 3

    return round(ex, 2)
