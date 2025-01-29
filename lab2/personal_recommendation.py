import pandas as pd
import pickle

original_ratings = pd.read_csv("Ratings.csv")
books = pd.read_csv("Books.csv")
zero_ratings = original_ratings[original_ratings['Book-Rating'] == 0]
target_user = zero_ratings['User-ID'].value_counts().idxmax()
user_zero_books = zero_ratings[zero_ratings['User-ID'] == target_user]['ISBN']
valid_books = user_zero_books[user_zero_books.isin(books['ISBN'])]
with open('svd_model.pkl', 'rb') as svd_file:
    model_svd = pickle.load(svd_file)
with open('linear_model.pkl', 'rb') as linear_file:
    pipeline = pickle.load(linear_file)
svd_predictions = []
for isbn in valid_books:
    try:
        pred = model_svd.predict(target_user, isbn)
        svd_predictions.append((isbn, pred.est))
    except:
        continue
svd_df = pd.DataFrame(svd_predictions, columns=['ISBN', 'SVD_Rating'])
high_rated = svd_df[svd_df['SVD_Rating'] >= 8]
books_to_predict = books[books['ISBN'].isin(high_rated['ISBN'])]
X_pred = books_to_predict[['Book-Title', 'Book-Author', 'Publisher', 'Year-Of-Publication']]
linear_ratings = pipeline.predict(X_pred)
recommendations = pd.DataFrame({'ISBN': books_to_predict['ISBN'], 'Title': books_to_predict['Book-Title'], 'Linear_Rating': linear_ratings}).sort_values('Linear_Rating', ascending=False)
recommendations.to_csv('personal_recommendation.csv', index=False)