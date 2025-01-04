import pandas as pd
import pickle
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from surprise import Dataset, Reader
import nltk
from nltk.corpus import stopwords

nltk.download("stopwords")
nltk.download("punkt")

def title_preprocessing(text: str) -> str:
    """Preprocess book titles"""
    stop_words = set(stopwords.words("english"))
    tokens = nltk.word_tokenize(str(text).lower())
    tokens = [word for word in tokens if word.isalnum() and word not in stop_words]
    return " ".join(tokens)

books = pd.read_csv("Books.csv")
ratings = pd.read_csv("Ratings.csv")

ratings["Book-Rating"] = ratings["Book-Rating"].fillna(0)

user_with_most_zeros = ratings[ratings["Book-Rating"] == 0]["User-ID"].value_counts().idxmax()
zero_rated_books = ratings[(ratings["User-ID"] == user_with_most_zeros) & (ratings["Book-Rating"] == 0)]

print(f"Рекомендации для пользователя {user_with_most_zeros}")

with open("svd.pkl", "rb") as file:
    svd = pickle.load(file)

reader = Reader(rating_scale=(1, 10))
data = Dataset.load_from_df(ratings[['User-ID', 'ISBN', 'Book-Rating']], reader)
books_with_high_predictions = []

for isbn in zero_rated_books["ISBN"]:
    prediction = svd.predict(user_with_most_zeros, isbn)
    if prediction.est >= 8:
        books_with_high_predictions.append((isbn, prediction.est))

print(f"Found {len(books_with_high_predictions)} books with rating >= 8")

books = books.drop(columns=['Image-URL-S', 'Image-URL-M', 'Image-URL-L'])

le_author = LabelEncoder()
le_publisher = LabelEncoder()
books['Book-Author'] = le_author.fit_transform(books['Book-Author'])
books['Publisher'] = le_publisher.fit_transform(books['Publisher'])

books['Book-Title'] = books['Book-Title'].apply(title_preprocessing)
tfidf = TfidfVectorizer(max_features=1001)
tfidf_matrix = tfidf.fit_transform(books['Book-Title']).toarray()

high_prediction_isbns = [book[0] for book in books_with_high_predictions]
books_for_linreg = books[books['ISBN'].isin(high_prediction_isbns)]

numerical_features = ['Book-Author', 'Publisher', 'Year-Of-Publication']
feature_matrix = np.hstack([
    books_for_linreg[numerical_features].values,
    tfidf.transform(books_for_linreg['Book-Title']).toarray()
])

with open("linreg.pkl", "rb") as file:
    linreg = pickle.load(file)

scaler = StandardScaler()
scaled_features = scaler.fit_transform(feature_matrix)

linreg_predictions = []
for i, isbn in enumerate(books_for_linreg['ISBN']):
    prediction = linreg.predict(scaled_features[i].reshape(1, -1))[0]
    linreg_predictions.append((isbn, prediction))

sorted_books = sorted(linreg_predictions, key=lambda x: x[1], reverse=True)

with open("personal_recommendation.txt", "w", encoding='utf-8') as file:
    file.write(f"Рекомендации для пользователя {user_with_most_zeros}\n")
    file.write("-" * 50 + "\n\n")
    
    for i, (isbn, rating) in enumerate(sorted_books, 1):
        book_info = books[books['ISBN'] == isbn].iloc[0]
        original_author = books[books['ISBN'] == isbn]['Book-Author'].index[0]
        file.write(f"{i}. ISBN: {isbn}\n")
        file.write(f"   Title: {book_info['Book-Title']}\n")
        file.write(f"   Author: {books.iloc[original_author]['Book-Author']}\n")
        file.write(f"   Year: {int(book_info['Year-Of-Publication'])}\n")
        file.write(f"   Predicted Rating: {rating:.2f}\n\n")