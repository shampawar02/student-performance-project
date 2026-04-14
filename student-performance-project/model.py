import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pickle

df = pd.read_csv("data.csv")

X = df[['study_hours','attendance','previous_score']]
y = df['final_score']

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2)

model = LinearRegression()
model.fit(X_train,y_train)

pickle.dump(model, open("model.pkl","wb"))

print("Model trained and saved!")
