import pandas as pd
import numpy as np
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler


def create_model(data):
    X = data.drop(['diagnosis'], axis=1)
    y = data['diagnosis']
    scalar = StandardScaler()
    X = scalar.fit_transform(X)
    model = LogisticRegression()
    train_X, test_X, train_y, test_y = train_test_split(X, y, test_size=0.2, random_state=42)
    model.fit(train_X, train_y)
    predictions = model.predict(test_X)
    print("Model Accuracy:", model.score(test_X, test_y))
    print(classification_report(test_y, predictions))
    return model,scalar


def cleaned_data():
    data = pd.read_csv('data.csv')
    data = data.drop(['id'], axis=1)
    data['diagnosis'] = data['diagnosis'].map({'M': 1, 'B': 0})
    return data


def main():
    data = cleaned_data()
    print(data.head())
    model,scalar = create_model(data)

    with open('model.pkl','wb') as f:
        pickle.dump(model,f)
    with open('scalar.pkl','wb') as f:
        pickle.dump(scalar,f)



if __name__ == "__main__":
    main()







