import pandas as pd
import joblib


def predict_with_svd(ratings_df, svd_model):
    zero_ratings_count = ratings_df[ratings_df["Book-Rating"] == 0].groupby("User-ID")["Book-Rating"].count()
    target_user = zero_ratings_count.idxmax()
    zero_books = ratings_df[(ratings_df["User-ID"] == target_user) & (ratings_df["Book-Rating"] == 0)]["ISBN"].unique()
    testset = [(target_user, isbn, 0) for isbn in zero_books]
    predictions = svd_model.test(testset)
    candidate_books = [pred.iid for pred in predictions if pred.est >= 8]
    return candidate_books, predictions


def predict_with_linreg(books_df, linreg_model, candidate_books, svd_predictions):
    candidate_data = books_df[books_df["ISBN"].isin(candidate_books)].copy()
    X_candidates = candidate_data[["Book-Title","Book-Author","Publisher","Year-Of-Publication"]]
    pred_linreg = linreg_model.predict(X_candidates)
    candidate_data["Predicted-Mean-Rating"] = pred_linreg
    candidate_data.sort_values("Predicted-Mean-Rating", ascending=False, inplace=True)
    linreg_predictions = candidate_data[["ISBN","Book-Title","Book-Author","Predicted-Mean-Rating"]].head(10)
    svd_predictions = pd.DataFrame(
        [(pred.uid, pred.iid, pred.est) for pred in svd_predictions if pred.iid in candidate_books],
        columns=["User-ID", "ISBN", "SVD_Predicted_Rating"]
    )
    return linreg_predictions, svd_predictions


def main():
    ratings_df = pd.read_csv("Ratings.csv")
    books_df = pd.read_csv("Books.csv")
    svd_model = joblib.load("svd.pkl")
    linreg_model = joblib.load("linreg.pkl")

    candidate_books, svd_predictions = predict_with_svd(ratings_df, svd_model)
    linreg_predictions, svd_predictions = predict_with_linreg(books_df, linreg_model, candidate_books, svd_predictions)

    print(f"SVD recommendations:\n{svd_predictions}")
    print(f"Linreg recommendations:\n{linreg_predictions}")


if __name__ == "__main__":
    main()


"""
SVD recommendations:
    User-ID        ISBN  SVD_Predicted_Rating
0    198711  0060508302              8.139897
1    198711  0060915544              8.058368
2    198711  0064400042              8.527617
3    198711  0064400557              8.185512
4    198711  0064401847              8.145014
5    198711  0064405052              8.058328
6    198711  0064409422              8.237724
7    198711  0064471101              8.313481
8    198711  0307010856              8.180968
9    198711  0312950586              8.013859
10   198711  0345313860              8.203989
Linreg recommendations:
             ISBN                                         Book-Title        Book-Author  Predicted-Mean-Rating
24292  0064409422  The Lion, the Witch and the Wardrobe (Full-Col...        C. S. Lewis               9.103840
3459   0439064872   Harry Potter and the Chamber of Secrets (Book 2)      J. K. Rowling               8.914433
3847   0064400557                   Charlotte's Web (Trophy Newbery)        E. B. White               8.511838
900    0064405052                     The Magician's Nephew (Narnia)        C. S. Lewis               8.487075
3919   0836218353                                          Yukon Ho!     Bill Watterson               8.453254
2143   059035342X  Harry Potter and the Sorcerer's Stone (Harry P...      J. K. Rowling               8.386290
16780  0440498058                                  A Wrinkle In Time  MADELEINE L'ENGLE               8.321872
29663  0064471101              The Magician's Nephew (rack) (Narnia)        C. S. Lewis               8.283861
81536  0394829204                     There's a Wocket in My Pocket!           DR SEUSS               8.271539
14915  0312950586                                 Every Living Thing      James Herriot               8.127581
"""
