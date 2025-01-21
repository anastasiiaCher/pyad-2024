import pandas as pd
import pickle

# 1. Находим пользователя, у которого больше всего 0 среди рейтингов книг
ratings = pd.read_csv("Ratings.csv")
user_zero_counts = (
    ratings.groupby("User-ID")["Book-Rating"]
    .apply(lambda x: (x == 0).sum())
    .reset_index(name="Zero-Count")
)
user_with_most_zeros = user_zero_counts.loc[user_zero_counts["Zero-Count"].idxmax()]

# 2. Делаем предсказание SVD для книг, которым он "поставил" 0.
# Выберем те книги, у которых предсказанный рейтинг больше 8

user_id = user_with_most_zeros["User-ID"]

unrated_books = ratings[
    (ratings["User-ID"] == user_id) & (ratings["Book-Rating"] == 0)
]["ISBN"]

with open("svd.pkl", "rb") as f:
    svd = pickle.load(f)

predicted_ratings = []

for isbn in unrated_books:
    predicted_rating = svd.predict(user_id, isbn).est
    predicted_ratings.append((isbn, predicted_rating))

predicted_ratings = pd.DataFrame(
    predicted_ratings, columns=["ISBN", "Predicted-Rating-SVD"]
)

predicted_ratings = predicted_ratings[predicted_ratings["Predicted-Rating-SVD"] > 8]

# 4. Делаем предсказание LinReg для этих же книг.
books = pd.read_csv("Books.csv")

with open("linreg.pkl", "rb") as f:
    linreg = pickle.load(f)

filtered_books = books[books["ISBN"].isin(predicted_ratings["ISBN"])]
predictions_linreg = linreg.predict(filtered_books)

predicted_ratings["Predicted-Rating-linreg"] = predictions_linreg

# 5. Сортируем полученный на шаге 3 список по убыванию рейтинга линейной модели

predicted_ratings = predicted_ratings.sort_values(
    by=["Predicted-Rating-linreg"], ascending=False
)


# 6. Посмотрим на топ 5 рекомендаций:

books_top = predicted_ratings.merge(
    books[["ISBN", "Book-Title", "Book-Author", "Year-Of-Publication", "Publisher"]],
    on="ISBN",
    how="left",
)

top_5_books = books_top.head(5)

#   ISBN	    Predicted-Rating-SVD	Predicted-Rating-linreg	Book-Title	                Book-Author	    Year-Of-Publication	    Publisher
# 0	0671617028	8.183806	            9.165819	            The Color Purple	        Alice Walker	1985	                Pocket Books
# 1	0425115801	8.121735	            8.804892	            Lightning	                Dean R. Koontz	1996	                Berkley Publishing Group
# 2	0394900014	8.123255	            8.715327	            Cat in the Hat	            Seuss	        1957	                Random House Books for Young Readers
# 3	0345361792	8.021760	            8.663140	            A Prayer for Owen Meany	    John Irving	    1990	                Ballantine Books
# 4	0440235502	8.392044	            8.647927	            October Sky: A Memoir	    Homer Hickam	1999	                Dell
