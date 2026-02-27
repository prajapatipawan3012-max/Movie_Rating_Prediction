import pandas as pd
import joblib

# Load model
model = joblib.load("model/movie_rating_model.pkl")

# New movie input
movie = pd.DataFrame({
    'Genre': ['Drama'],
    'Director': ['Rajkumar Hirani'],
    'Actor 1': ['Aamir Khan'],
    'Actor 2': ['Kareena Kapoor'],
    'Actor 3': ['Boman Irani']
})

# Predict rating
prediction = model.predict(movie)
print("Predicted Movie Rating:", round(prediction[0], 2))
