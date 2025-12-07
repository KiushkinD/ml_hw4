from future import annotations

from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeRegressor

from typing import Optional


def score(clf, x, y):
    return roc_auc_score(y == 1, clf.predict_proba(x)[:, 1])


class Boosting:

    def __init__(
        self,
        base_model_class = DecisionTreeRegressor,
        base_model_params: Optional[dict] = None,
        n_estimators: int = 10,
        learning_rate: float = 0.1,
    ):
        self.base_model_class = base_model_class
        self.base_model_params: dict = {} if base_model_params is None else base_model_params

        self.n_estimators: int = n_estimators

        self.models: list = []
        self.gammas: list = []

        self.learning_rate: float = learning_rate

        self.history = defaultdict(list) # {"train_roc_auc": [], "train_loss": [], ...}

        self.sigmoid = lambda x: 1 / (1 + np.exp(-x))
        # loss expects y in {-1, 1} and z = model score (real-valued).
        self.loss_fn = lambda y, z: -np.log(self.sigmoid(y * z)).mean()
        # derivative d/dz of loss = -y * (1 - sigmoid(y*z))
        self.loss_derivative = lambda y, z: -y * (1 - self.sigmoid(y * z))

    def partial_fit(self, X, y):
        """
        Train a single base model on pseudo-residuals computed using self._current_predictions.
        Expects that self._current_predictions exists (set by fit) and that y is in original {0,1} or {-1,1}.
        After training updates self.models, self.gammas and self._current_predictions.
        """
        if not hasattr(self, "_current_predictions"):
            raise Exception("partial_fit requires self._current_predictions to be set. Call fit first.")

        # ensure y is in {-1, 1}
        y_trans = np.where(y == 1, 1, -1)

        # negative gradient (pseudo-residual): -dL/dz = y * (1 - sigmoid(y*z)) = y * sigmoid(-y*z)
        neg_gradient = y_trans * (1 - self.sigmoid(y_trans * self._current_predictions))

        # fit base regressor to pseudo-residuals
        model = self.base_model_class(**self.base_model_params)
        model.fit(X, neg_gradient)

        # predictions of new base model on X
        new_pred = model.predict(X)

        # find optimal multiplier gamma in [0,1] for update old + gamma * new_pred
        gamma = self.find_optimal_gamma(y_trans, self._current_predictions, new_pred)

        # effective step = learning_rate * gamma
        effective_gamma = self.learning_rate * gamma

        # update stored models and gammas
        self.models.append(model)
        self.gammas.append(effective_gamma)

        # update current predictions
        self._current_predictions = self._current_predictions + effective_gamma * new_pred

        return model, effective_gamma

    def fit(self, X_train, y_train, X_val=None, y_val=None, plot=False):
        """
        :param X_train: features array (train set)
        :param y_train: targets array (train set)
        :param X_val: features array (eval set)
        :param y_val: targets array (eval set)
        :param plot: bool 
        """
        # initialize predictions to zero (log-odds = 0 => proba = 0.5)
        train_predictions = np.zeros(y_train.shape[0])
        self._current_predictions = train_predictions

        # convert y for loss/metrics when needed inside functions
        y_train_trans = np.where(y_train == 1, 1, -1)
        y_val_trans = None
        if X_val is not None and y_val is not None:
            y_val_trans = np.where(y_val == 1, 1, -1)
            val_predictions = np.zeros(y_val.shape[0])

        for i in range(self.n_estimators):
            model, eff_gamma = self.partial_fit(X_train, y_train)
# compute and store train loss & roc_auc
            train_loss = self.loss_fn(y_train_trans, self._current_predictions)
            try:
                train_proba = self.sigmoid(self._current_predictions)
                train_auc = roc_auc_score(y_train == 1, train_proba)
            except Exception:
                train_auc = float("nan")

            self.history["train_loss"].append(train_loss)
            self.history["train_roc_auc"].append(train_auc)

            # validation metrics
            if X_val is not None and y_val is not None:
                # update val predictions incrementally using the latest trained model
                new_pred_val = model.predict(X_val)
                val_predictions = val_predictions + eff_gamma * new_pred_val
                val_loss = self.loss_fn(y_val_trans, val_predictions)
                try:
                    val_proba = self.sigmoid(val_predictions)
                    val_auc = roc_auc_score(y_val == 1, val_proba)
                except Exception:
                    val_auc = float("nan")

                self.history["val_loss"].append(val_loss)
                self.history["val_roc_auc"].append(val_auc)

        if plot:
            self.plot_history(X_val if X_val is not None else X_train, y_val if y_val is not None else y_train)

    def predict_proba(self, X):
        """
        Returns Nx2 array of probabilities for classes [0,1].
        We sum model predictions scaled by gammas to get a score (logit), then apply sigmoid.
        """
        if len(self.models) == 0:
            # return 0.5 for every instance
            n = X.shape[0]
            probs = np.vstack([np.ones(n) * 0.5, np.ones(n) * 0.5]).T
            return probs

        score = np.zeros(X.shape[0])
        for model, gamma in zip(self.models, self.gammas):
            score = score + gamma * model.predict(X)

        proba_pos = self.sigmoid(score)
        proba = np.vstack([1 - proba_pos, proba_pos]).T
        return proba

    def find_optimal_gamma(self, y, old_predictions, new_predictions) -> float:
        gammas = np.linspace(start=0, stop=1, num=100)
        losses = [self.loss_fn(y, old_predictions + gamma * new_predictions) for gamma in gammas]
        return gammas[np.argmin(losses)]

    def score(self, X, y):
        return score(self, X, y)
        
    def plot_history(self, X, y):
        """
        :param X: features array (any set) - not used for now
        :param y: targets array (any set)
        """
        import matplotlib.pyplot as plt

        plt.figure(figsize=(8, 4))
        if "train_loss" in self.history:
            plt.plot(self.history["train_loss"], label="train_loss")
        if "val_loss" in self.history:
            plt.plot(self.history["val_loss"], label="val_loss")
        plt.xlabel("n_estimators")
        plt.ylabel("loss")
        plt.legend()
        plt.title("Loss history")
        plt.show()

        plt.figure(figsize=(8, 4))
        if "train_roc_auc" in self.history:
            plt.plot(self.history["train_roc_auc"], label="train_roc_auc")
        if "val_roc_auc" in self.history:
            plt.plot(self.history["val_roc_auc"], label="val_roc_auc")
        plt.xlabel("n_estimators")
        plt.ylabel("roc_auc")
        plt.legend()
        plt.title("ROC AUC history")
        plt.show()