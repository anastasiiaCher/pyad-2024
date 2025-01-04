import pandas as pd
import pickle

from surprise import SVD
from surprise import Dataset, Reader
from surprise.accuracy import mae
from surprise.model_selection import train_test_split


def ratings_preprocessing(df):
    df_copy = df[df["Book-Rating"] > 0].copy()
    book_counts = df_copy["ISBN"].value_counts()
    filtered_books = book_counts[book_counts > 1].index
    df_copy = df_copy[df_copy["ISBN"].isin(filtered_books)]
    user_counts = df_copy["User-ID"].value_counts()
    filtered_users = user_counts[user_counts > 1].index
    df_copy = df_copy[df_copy["User-ID"].isin(filtered_users)]
    return df_copy


def modeling(ratings):
    reader = Reader(rating_scale=(1, 10))
    data = Dataset.load_from_df(ratings[["User-ID", "ISBN", "Book-Rating"]], reader)
    trainset, testset = train_test_split(data, test_size=0.2, random_state=42)
    svd = SVD(random_state=42)
    svd.fit(trainset)
    predictions = svd.test(testset)
    print(f"mae = {mae(predictions)}")

    with open("svd.pkl", "wb") as file:
        pickle.dump(svd, file)


def main():
    df = pd.read_csv("Ratings.csv")
    df = ratings_preprocessing(df)
    modeling(df)


if __name__ == "__main__":
    main()
