import numpy as np


def matrix_multiplication(matrix_a, matrix_b):
    """
    Задание 1. Функция для перемножения матриц с помощью списков и циклов.
    Вернуть нужно матрицу в формате списка.
    """
    if len(matrix_a[0]) != len(matrix_b):
        raise ValueError() 
    
    result = [[0 for _ in range(len(matrix_b[0]))] for _ in range(len(matrix_a))]
    
    for i in range(len(matrix_a)):
        for j in range(len(matrix_b[0])):
            for k in range(len(matrix_b)):
                result[i][j] += matrix_a[i][k] * matrix_b[k][j]
    
    return result


def parse_coefficients(coeff_str):
    """
    Преобразует строку коэффициентов в список чисел.
    """
    return [int(num) for num in coeff_str.split()]


def evaluate_polynomial(coefficients, x):
    """
    Вычисление значения полинома для заданного x.
    """
    result = 0
    for i, coeff in enumerate(coefficients):
        result += coeff * (x ** (len(coefficients) - i - 1))
    return result


def derivative(coefficients):
    """
    Вычисление производной полинома.
    """
    derivative_coeffs = []
    degree = len(coefficients) - 1
    for i in range(len(coefficients) - 1):
        derivative_coeffs.append(coefficients[i] * degree)
        degree -= 1
    return derivative_coeffs


def find_roots(coefficients, start=-100, end=100, step=0.01):
    """
    Поиск корней полинома методом подстановки.
    """
    roots = []
    x = start
    while x <= end:
        y = evaluate_polynomial(coefficients, x)
        if abs(y) < step: 
            roots.append(round(x, 2))
        x += step
    return roots


def functions(a_1, a_2):
    """
    Задание 2. На вход поступает две строки, содержащие коэффициенты двух функций.
    Необходимо найти точки экстремума функции и определить, есть ли у функций общие решения.
    Вернуть нужно координаты найденных решения списком, если они есть. None, если их бесконечно много.
    """

    coeffs1 = parse_coefficients(a_1)
    coeffs2 = parse_coefficients(a_2)


    if  coeffs1 ==  coeffs2:
        return None


    common_roots = []
    for x in range(-100, 101):  
        value1 = evaluate_polynomial(coeffs1, x)
        value2 = evaluate_polynomial( coeffs2, x)
        if abs(value1 - value2) < 0.01: 
            common_roots.append((x, round(value1, 2)))

    return common_roots



def skew(x):
    """
    Задание 3. Функция для расчета коэффициента асимметрии.
    Необходимо вернуть значение коэффициента асимметрии, округленное до 2 знаков после запятой.
    """
    x = np.array(x)
    mean = np.mean(x)
    std_dev = np.std(x, ddof=0)
    n = len(x)
    
    skewness = (np.sum((x - mean)**3) / n) / (std_dev**3)
    
    return round(skewness, 2)


def kurtosis(x):
    """
    Задание 3. Функция для расчета коэффициента эксцесса.
    Необходимо вернуть значение коэффициента эксцесса, округленное до 2 знаков после запятой.
    """
    x = np.array(x)
    mean = np.mean(x)
    std_dev = np.std(x, ddof=0) 
    n = len(x)
    
    kurt = (np.sum((x - mean)**4) / n) / (std_dev**4) - 3 
    
    return round(kurt, 2)