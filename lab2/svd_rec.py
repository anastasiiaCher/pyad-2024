import pandas as pd
import pickle

from sklearn.model_selection import GridSearchCV
from surprise import SVD
from surprise import Dataset, Reader
from surprise.model_selection import train_test_split
from surprise import accuracy


def ratings_preprocessing(df: pd.DataFrame) -> pd.DataFrame:
    """Функция для предобработки таблицы Ratings.scv"""

    df["Book-Rating"] = df["Book-Rating"].replace(0, pd.NA)
    
    avg_ratings = df.groupby("ISBN")["Book-Rating"].mean().reset_index()
    avg_ratings.rename(columns={"Book-Rating": "Average-Rating"}, inplace=True)
    
    df = pd.merge(df, avg_ratings, on="ISBN", how="left")
    
    df = df.dropna(subset=["Average-Rating"])
    
    book_counts = df.groupby("ISBN")["Book-Rating"].count()
    books_to_remove = book_counts[book_counts == 1].index
    df = df[~df["ISBN"].isin(books_to_remove)]
    
    user_counts = df.groupby("User-ID")["ISBN"].count()
    users_to_remove = user_counts[user_counts == 1].index
    df = df[~df["User-ID"].isin(users_to_remove)]
    
    return df


def modeling(ratings: pd.DataFrame) -> None:
    """В этой функции нужно выполнить следующие шаги:
    1. Разбить данные на тренировочную и обучающую выборки
    2. Обучить и протестировать SVD
    3. Подобрать гиперпараметры (при необходимости)
    4. Сохранить модель"""

    reader = Reader(rating_scale=(1, 10))
    data = Dataset.load_from_df(ratings[['User-ID', 'ISBN', 'Average-Rating']], reader)
    trainset, testset = train_test_split(data, test_size=0.2, random_state=42)

    param_grid = {
        'n_factors': [50, 100, 150],
        'lr_all': [0.002, 0.005, 0.01],
        'reg_all': [0.02, 0.05, 0.1]
    }
    # Лучшие параметры: {'n_factors': 50, 'lr_all': 0.01, 'reg_all': 0.05}

    grid_search = GridSearchCV(SVD, param_grid, measures=['mae'], cv=3, n_jobs=-1)
    grid_search.fit(data)

    best_params = grid_search.best_params['mae']
    svd = SVD(**best_params)
    svd.fit(trainset)

    predictions = svd.test(testset)
    mae_score = accuracy.mae(predictions)
    print(f"MAE: {mae_score:.4f}")

    with open("svd.pkl", "wb") as file:
        pickle.dump(svd, file)


if __name__ == "__main__":
    ratings = pd.read_csv("Ratings.csv")
    ratings = ratings_preprocessing(ratings)
    modeling(ratings)