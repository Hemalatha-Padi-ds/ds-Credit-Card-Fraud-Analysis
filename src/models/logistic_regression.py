from sklearn.linear_model import LogisticRegression
def train_logistic_regression(X_train, y_train):
    model = LogisticRegression(
        max_iter=1000,
        random_state=22,
        class_weight=None,
        solver="lbfgs"
    )
    model.fit(X_train, y_train)
    print("Logistic Regression training completed!")
    print(
        "Iterations used:",
        model.n_iter_
    )
    return model
