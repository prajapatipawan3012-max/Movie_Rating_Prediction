import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
df = pd.read_csv("data/IMDb Movies India.csv", encoding="latin1")

# Select useful columns
df = df[['Genre', 'Director', 'Actor 1', 'Actor 2', 'Actor 3', 'Rating']]

# Drop missing values
df.dropna(inplace=True)

# ---------------- DATA EXPLORATION ----------------
print("Dataset Shape:", df.shape)
print(df.head())

# Rating distribution (like YouTube video)
plt.figure()
sns.histplot(df['Rating'], bins=10)
plt.title("Rating Distribution")
plt.show()

# ---------------- FEATURE & TARGET ----------------
X = df.drop('Rating', axis=1)
y = df['Rating']

categorical_features = X.columns.tolist()

# ---------------- PREPROCESSING ----------------
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ]
)

# ---------------- MODEL ----------------
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(
        n_estimators=150,
        random_state=42
    ))
])

# ---------------- TRAIN TEST SPLIT ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------- TRAIN MODEL ----------------
model.fit(X_train, y_train)

# ---------------- EVALUATION ----------------
y_pred = model.predict(X_test)

print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# ---------------- SAVE MODEL ----------------
joblib.dump(model, "model/movie_rating_model.pkl")
print("Model saved as movie_rating_model.pkl")
