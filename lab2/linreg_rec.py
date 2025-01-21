import pickle
import nltk
import pandas as pd

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

nltk.download("stopwords")
nltk.download("punkt")
nltk.download("punkt_tab")


def books_preprocessing(books: pd.DataFrame) -> pd.DataFrame:
    """Функция для предобработки таблицы Books.scv"""

    # Исправим склеенные колонки названия книги и автора и как следствие смещение колонок:
    ids = [209538, 220731, 221678]
    for id in ids:
        book = books.iloc[id]
        title, author = book["Book-Title"].split('\\";')
        values = book.tolist()
        shifted_values = [values[0]] + [title, author] + values[2:-1]
        books.iloc[id] = shifted_values

    # Исправим колонку с годом публикации
    books["Year-Of-Publication"] = books["Year-Of-Publication"].astype(int)
    # Книги, у которых год = 0
    zero_year_books = books[books["Year-Of-Publication"] == 0]
    # Книги, у которых год еще не наступил
    future_years_books = books[books["Year-Of-Publication"] > 2024]
    books = books.drop(future_years_books.index)
    books = books.drop(zero_year_books.index)
    # Прочие пропуски
    null_books = books[(books["Book-Author"].isnull()) | (books["Publisher"].isnull())]
    books = books.drop(null_books.index)
    # Уберем колонки с фото обложек
    books = books.drop(columns=["Image-URL-S", "Image-URL-M", "Image-URL-L"])

    return books


def ratings_preprocessing(ratings: pd.DataFrame) -> pd.DataFrame:
    """Функция для предобработки таблицы Ratings.scv
    Целевой переменной в этой задаче будет средний рейтинг книги,
    поэтому в предобработку (помимо прочего) нужно включить:
    1. Замену оценки книги пользователем на среднюю оценку книги всеми пользователями.
    2. Расчет числа оценок для каждой книги (опционально)."""

    ratings = ratings[ratings["Book-Rating"] != 0]

    books_count = ratings["ISBN"].value_counts()
    one_book_count = books_count[books_count == 1].index
    ratings = ratings[~ratings["ISBN"].isin(one_book_count)]

    user_count = ratings["User-ID"].value_counts()
    one_user_count = user_count[user_count == 1].index
    ratings = ratings[~ratings["User-ID"].isin(one_user_count)]

    ratings = ratings.drop_duplicates()
    ratings.dropna(inplace=True)

    # Замена оценки книги пользователем на среднюю оценку книги всеми пользователями
    ratings = ratings.groupby("ISBN").agg({"Book-Rating": "mean"})

    return ratings


def title_preprocessing(text: str) -> str:
    """Функция для нормализации текстовых данных в стобце Book-Title:
    - токенизация
    - удаление стоп-слов
    - удаление пунктуации
    Опционально можно убрать шаги или добавить дополнительные.
    """
    tokens = [word.lower() for word in word_tokenize(text)]
    tokens = [word for word in tokens if word.isalnum()]

    stop_words = set(stopwords.words("english"))

    tokens = [word for word in tokens if word not in stop_words]
    preprocessed_text = " ".join(tokens)

    return preprocessed_text


def modeling(books: pd.DataFrame, ratings: pd.DataFrame) -> None:
    """В этой функции нужно выполнить следующие шаги:
    1. Бинаризовать или представить в виде чисел категориальные столбцы (кроме названий)
    2. Разбить данные на тренировочную и обучающую выборки
    3. Векторизовать подвыборки и создать датафреймы из векторов (размер вектора названия в тестах – 1000)
    4. Сформировать итоговые X_train, X_test, y_train, y_test
    5. Обучить и протестировать SGDRegressor
    6. Подобрать гиперпараметры (при необходимости)
    7. Сохранить модель"""

    books = books_preprocessing(books)
    books["Book-Title"] = books["Book-Title"].apply(title_preprocessing)
    ratings = ratings_preprocessing(ratings)
    df = pd.merge(ratings, books, on="ISBN")

    column_trans = ColumnTransformer(
        transformers=[
            ("tfidf", TfidfVectorizer(max_features=1000), "Book-Title"),
            ("scale", StandardScaler(), ["Year-Of-Publication"]),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore"),
                ["Publisher", "Book-Author"],
            ),
        ]
    )

    X = df[["Book-Title", "Book-Author", "Year-Of-Publication", "Publisher"]]
    y = df["Book-Rating"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", column_trans),
            ("regressor", SGDRegressor(random_state=10)),
        ]
    )

    pipeline.fit(X_train, y_train)

    prediction = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, prediction)
    print(f"MAE: {mae}")

    with open("linreg.pkl", "wb") as file:
        pickle.dump(pipeline, file)


if __name__ == "__main__":
    ratings = pd.read_csv("Ratings.csv")
    books = pd.read_csv("Books.csv")
    modeling(books, ratings)
