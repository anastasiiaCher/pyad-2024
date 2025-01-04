import pickle

import nltk
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

nltk.download("punkt")
nltk.download("stopwords")


def ratings_preprocessing(df):
    df_copy = df[df["Book-Rating"] > 0].copy()
    book_counts = df_copy["ISBN"].value_counts()
    filtered_books = book_counts[book_counts > 1].index
    df_copy = df_copy[df_copy["ISBN"].isin(filtered_books)]
    user_counts = df_copy["User-ID"].value_counts()
    filtered_users = user_counts[user_counts > 1].index
    df_copy = df_copy[df_copy["User-ID"].isin(filtered_users)]
    return df_copy


def shift_invalid_rows(row, start_index, columns):
    for i in range(len(columns) - 1, start_index, -1):
        row[columns[i]] = row[columns[i - 1]]
    row[columns[start_index]] = np.nan
    return row


def books_preprocessing(df):
    df.drop(columns=["Image-URL-S", "Image-URL-M", "Image-URL-L"], inplace=True)
    invalid_rows = df[df["Year-Of-Publication"].str.match("[^0-9]", na=False)]
    columns = df.columns.tolist()
    start_index = columns.index("Book-Author")
    df.loc[invalid_rows.index] = df.loc[invalid_rows.index].apply(
        shift_invalid_rows,
        axis=1,
        start_index=start_index,
        columns=columns
    )
    df["Year-Of-Publication"] = pd.to_numeric(df["Year-Of-Publication"], errors="coerce")
    return df


def modeling(books, ratings):
    book_mean_rating = ratings.groupby("ISBN")["Book-Rating"].mean().reset_index().rename(
        columns={"Book-Rating": "Mean-Rating"})
    linreg_input_data = books.merge(book_mean_rating, on="ISBN", how="inner")
    linreg_input_data.dropna(subset=["Mean-Rating"], inplace=True)
    X = linreg_input_data[["Book-Title", "Book-Author", "Publisher", "Year-Of-Publication"]]
    y = linreg_input_data["Mean-Rating"]
    title_vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
    encoder = OneHotEncoder(handle_unknown='ignore')
    scaler = StandardScaler()
    preprocessor = ColumnTransformer(transformers=[
        ("title", title_vectorizer, "Book-Title"),
        ("author", encoder, ["Book-Author"]),
        ("publisher", encoder, ["Publisher"]),
        ("year", scaler, ["Year-Of-Publication"])
    ])
    model_linreg = Pipeline([
        ("preprocessing", preprocessor),
        ("regressor", SGDRegressor(random_state=42, max_iter=1000, tol=1e-3))
    ])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model_linreg.fit(X_train, y_train)
    y_pred = model_linreg.predict(X_test)
    print(f"mae = {mean_absolute_error(y_test, y_pred)}")

    with open("linreg.pkl", "wb") as file:
        pickle.dump(model_linreg, file)


def main():
    ratings_df = pd.read_csv("Ratings.csv")
    ratings_df = ratings_preprocessing(ratings_df)
    books_df = pd.read_csv("Books.csv")
    books_df = books_preprocessing(books_df)
    modeling(books_df, ratings_df)


if __name__ == "__main__":
    main()
