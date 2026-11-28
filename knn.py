from sklearn.neighbors import KNeighborsClassifier
def train_knn(X_train, y_train):
    model = KNeighborsClassifier(
        n_neighbors=5,
        metric="euclidean",
        weights="uniform"
    )
    model.fit(X_train, y_train)
    print("KNN training completed!")
    return model