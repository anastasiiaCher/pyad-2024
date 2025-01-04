import pickle
import re
import nltk
import numpy as np
import pandas as pd
import sklearn

from nltk.corpus import stopwords
from sklearn.calibration import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

nltk.download("stopwords")
nltk.download("punkt")
nltk.download("punkt_tab")

MAX_ALLOWED_YEAR = 2024


def books_preprocessing(df: pd.DataFrame) -> pd.DataFrame:
    """Функция для предобработки таблицы Books.scv"""

    df['Year-Of-Publication'] = pd.to_numeric(df['Year-Of-Publication'], errors='coerce')
    df.loc[(df['Year-Of-Publication'] > MAX_ALLOWED_YEAR) | (df['Year-Of-Publication'] < 0), 'Year-Of-Publication'] = np.nan

    df.dropna(inplace=True)
    df.drop(columns=['Image-URL-S', 'Image-URL-M', 'Image-URL-L'], inplace=True) 

    return df


def ratings_preprocessing(df: pd.DataFrame) -> pd.DataFrame:
    """Функция для предобработки таблицы Ratings.scv
    Целевой переменной в этой задаче будет средний рейтинг книги,
    поэтому в предобработку (помимо прочего) нужно включить:
    1. Замену оценки книги пользователем на среднюю оценку книги всеми пользователями.
    2. Расчет числа оценок для каждой книги (опционально)."""

    df = df[df['Book-Rating'] != 0]

    avg_ratings = df.groupby('ISBN')['Book-Rating'].mean()
    df['Book-Rating'] = df['ISBN'].map(avg_ratings)

    return df


def title_preprocessing(text: str) -> str:
    """Функция для нормализации текстовых данных в стобце Book-Title:
    - токенизация
    - удаление стоп-слов
    - удаление пунктуации
    Опционально можно убрать шаги или добавить дополнительные.
    """

    stop_words = set(stopwords.words("english"))
    tokens = nltk.word_tokenize(text.lower())
    tokens = [word for word in tokens if word.isalnum() and word not in stop_words]
    processed_text = " ".join(tokens)

    return processed_text


def modeling(books: pd.DataFrame, ratings: pd.DataFrame) -> None:
    """В этой функции нужно выполнить следующие шаги:
    1. Бинаризовать или представить в виде чисел категориальные столбцы (кроме названий)
    2. Разбить данные на тренировочную и обучающую выборки
    3. Векторизовать подвыборки и создать датафреймы из векторов (размер вектора названия в тестах – 1000)
    4. Сформировать итоговые X_train, X_test, y_train, y_test
    5. Обучить и протестировать SGDRegressor
    6. Подобрать гиперпараметры (при необходимости)
    7. Сохранить модель"""

    le_author = LabelEncoder()
    books['Book-Author'] = le_author.fit_transform(books['Book-Author'])

    le_publisher = LabelEncoder()
    books['Publisher'] = le_publisher.fit_transform(books['Publisher'])

    tfidf = TfidfVectorizer(max_features=1000)
    books['Book-Title'] = books['Book-Title'].apply(title_preprocessing)
    tfidf_matrix = tfidf.fit_transform(books['Book-Title']).toarray()

    merged_data = ratings.merge(books, on='ISBN')
    numerical_features = ['Book-Author', 'Publisher', 'Year-Of-Publication']
    X = pd.concat([merged_data[numerical_features], pd.DataFrame(tfidf_matrix)], axis=1)
    y = merged_data['Book-Rating']

    test_data = pd.read_csv("linreg_test.csv")
    test_features = test_data.columns.drop("y")
    X = X.reindex(columns=test_features, fill_value=0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    linreg = SGDRegressor(random_state=42)
    linreg.fit(X_train, y_train)

    y_pred = linreg.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    print(f"MAE: {mae}")

    with open("linreg.pkl", "wb") as file:
        pickle.dump(linreg, file)
    


if __name__ == "__main__":
    books = pd.read_csv("Books.csv")
    ratings = pd.read_csv("Ratings.csv")

    books = books_preprocessing(books)
    ratings = ratings_preprocessing(ratings)
    
    modeling(books, ratings)
