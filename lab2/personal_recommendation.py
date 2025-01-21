import pandas as pd
import joblib


# Загрузка данных и моделей
def load_data_and_models():
    ratings_data = pd.read_csv("Ratings.csv")
    books_data = pd.read_csv("Books.csv")
    svd_model = joblib.load("svd.pkl")
    linreg_model = joblib.load("linreg.pkl")
    return ratings_data, books_data, svd_model, linreg_model


# Поиск пользователя с максимальным количеством оценок "0"
def find_user_with_most_zero_ratings(ratings_df):
    zero_counts = ratings_df[ratings_df["Book-Rating"] == 0].groupby("User-ID")["Book-Rating"].count()
    return zero_counts.idxmax()


# Получение списка книг с рейтингом "0" для конкретного пользователя
def get_zero_rated_books(ratings_df, user_id):
    return ratings_df[(ratings_df["User-ID"] == user_id) & (ratings_df["Book-Rating"] == 0)]["ISBN"].unique()


# Генерация рекомендаций с использованием SVD
def generate_svd_recommendations(svd_model, user_id, books_isbn):
    predictions = svd_model.test([(user_id, isbn, 0) for isbn in books_isbn])
    return [pred.iid for pred in predictions if pred.est >= 8]


# Оценка и сортировка книг с использованием линейной регрессии
def rank_books_with_linreg(books_df, svd_recommendations, linreg_model):
    filtered_books = books_df[books_df["ISBN"].isin(svd_recommendations)].copy()
    filtered_books["Predicted-Mean-Rating"] = linreg_model.predict(
        filtered_books[["Book-Title", "Book-Author", "Publisher", "Year-Of-Publication"]]
    )
    sorted_books = filtered_books.sort_values("Predicted-Mean-Rating", ascending=False)
    return sorted_books[["ISBN", "Book-Title", "Book-Author", "Predicted-Mean-Rating"]].head(10)


# Основная логика
if __name__ == "__main__":
    ratings, books, svd, linreg = load_data_and_models()

    user_with_most_zeros = find_user_with_most_zero_ratings(ratings)
    zero_rated_books = get_zero_rated_books(ratings, user_with_most_zeros)

    svd_recommendations = generate_svd_recommendations(svd, user_with_most_zeros, zero_rated_books)

    top_books = rank_books_with_linreg(books, svd_recommendations, linreg)

    print(top_books)
