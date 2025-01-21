import pandas as pd
import pickle

from surprise import SVD
from surprise import Dataset, Reader
from surprise.model_selection import train_test_split, GridSearchCV
from surprise import accuracy


def ratings_preprocessing(ratings: pd.DataFrame) -> pd.DataFrame:
    """Функция для предобработки таблицы Ratings.scv"""

    ratings = ratings[ratings["Book-Rating"] != 0]

    books_count = ratings["ISBN"].value_counts()
    one_book_count = books_count[books_count == 1].index
    ratings = ratings[~ratings["ISBN"].isin(one_book_count)]

    user_count = ratings["User-ID"].value_counts()
    one_user_count = user_count[user_count == 1].index
    ratings = ratings[~ratings["User-ID"].isin(one_user_count)]

    ratings = ratings.drop_duplicates()
    ratings.dropna(inplace=True)
    return ratings


def modeling(ratings: pd.DataFrame) -> None:
    """В этой функции нужно выполнить следующие шаги:
    1. Разбить данные на тренировочную и обучающую выборки
    2. Обучить и протестировать SVD
    3. Подобрать гиперпараметры (при необходимости)
    4. Сохранить модель"""

    ratings_preprocessed = ratings_preprocessing(ratings)

    data = Dataset.load_from_df(ratings_preprocessed, Reader(rating_scale=(1, 10)))
    trainset, testset = train_test_split(data, test_size=0.1, random_state=10)
    svd = SVD()
    svd.fit(trainset)
    predictions = svd.test(testset)

    accuracy.mae(predictions)

    with open("svd.pkl", "wb") as file:
        pickle.dump(svd, file)


if __name__ == "__main__":
    ratings = pd.read_csv("Ratings.csv")
    modeling(ratings)
