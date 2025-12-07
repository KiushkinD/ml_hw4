from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeRegressor

from typing import Optional
import matplotlib.pyplot as plt


def score(clf, x, y):
    return roc_auc_score(y == 1, clf.predict_proba(x)[:, 1])


class Boosting:

    def __init__(
        self,
        base_model_class=DecisionTreeRegressor,
        base_model_params: Optional[dict] = None,
        n_estimators: int = 100,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        max_depth: int = 3,
    ):
        self.base_model_class = base_model_class
        

        if base_model_params is None:
            self.base_model_params = {'max_depth': max_depth, 'min_samples_split': 10}
        else:
            self.base_model_params = base_model_params

        self.n_estimators: int = n_estimators
            
        self.models: list = []
        self.gammas: list = []
            
        self.learning_rate: float = learning_rate
            
        self.subsample: float = subsample
        self.max_depth = max_depth
        
        self.history = defaultdict(list)

        self.sigmoid = lambda x: 1 / (1 + np.exp(-x))
        self.loss_fn = lambda y, z: np.log(1 + np.exp(-y * z)).mean()
        self.loss_derivative = lambda y, z: -y * self.sigmoid(-y * z)

    def partial_fit(self, X, y, current_predictions):

        if self.subsample < 1.0:
            n_samples = X.shape[0]
            idx = np.random.choice(n_samples, size=int(n_samples * self.subsample), replace=False)
            X_sub = X[idx]
            y_sub = y[idx]
            current_pred_sub = current_predictions[idx]
        else:
            X_sub = X
            y_sub = y
            current_pred_sub = current_predictions

        residuals = -self.loss_derivative(y_sub, current_pred_sub)

        model = self.base_model_class(**self.base_model_params)
        model.fit(X_sub, residuals)

        new_predictions = model.predict(X)

        gamma = self.find_optimal_gamma(y, current_predictions, new_predictions)

        self.models.append(model)
        self.gammas.append(gamma)

        updated_predictions = current_predictions + self.learning_rate * gamma * new_predictions
        
        return updated_predictions

    def fit(self, X_train, y_train, X_val=None, y_val=None, plot=False):
        y_train_transformed = 2 * y_train - 1
        train_predictions = np.zeros(y_train.shape[0])
        
        if X_val is not None and y_val is not None:
            y_val_transformed = 2 * y_val - 1
            val_predictions = np.zeros(y_val.shape[0])
        
        for i in range(self.n_estimators):
            train_predictions = self.partial_fit(X_train, y_train_transformed, train_predictions)
            
            if X_val is not None and y_val is not None:
                val_predictions += self.learning_rate * self.gammas[-1] * self.models[-1].predict(X_val)
            
            train_proba = self.predict_proba(X_train)[:, 1]
            train_roc_auc = roc_auc_score(y_train, train_proba)
            train_loss = self.loss_fn(y_train_transformed, train_predictions)
            
            self.history["train_loss"].append(train_loss)
            self.history["train_roc_auc"].append(train_roc_auc)
            
            if X_val is not None and y_val is not None:
                val_loss = self.loss_fn(y_val_transformed, val_predictions)
                val_proba = self.predict_proba(X_val)[:, 1]
                val_roc_auc = roc_auc_score(y_val, val_proba)
                
                self.history["val_loss"].append(val_loss)
                self.history["val_roc_auc"].append(val_roc_auc)
                
            if (i + 1) % 10 == 0 or i == 0:
                print(f"Iteration {i+1}/{self.n_estimators}: Train Loss = {train_loss:.4f}, Train ROC-AUC = {train_roc_auc:.4f}")
                if X_val is not None and y_val is not None:
                    print(f"              Val Loss = {val_loss:.4f}, Val ROC-AUC = {val_roc_auc:.4f}")
        
        if plot:
            self.plot_history(X_val if X_val is not None else X_train, 
                            y_val if y_val is not None else y_train)

    def predict_proba(self, X):
        predictions = np.zeros(X.shape[0])
        for model, gamma in zip(self.models, self.gammas):
            predictions += self.learning_rate * gamma * model.predict(X)
        proba_1 = self.sigmoid(predictions)
        proba_1 = np.clip(proba_1, 1e-15, 1 - 1e-15)
        proba_0 = 1 - proba_1
        return np.column_stack([proba_0, proba_1])

    def find_optimal_gamma(self, y, old_predictions, new_predictions) -> float:
        gammas = np.linspace(start=0, stop=1, num=100)
        losses = [self.loss_fn(y, old_predictions + gamma * new_predictions) for gamma in gammas]
        return gammas[np.argmin(losses)]

    def score(self, X, y):
        return score(self, X, y)
    
    def plot_history(self, X=None, y=None):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(self.history["train_loss"], label="Train Loss", color="blue")
        
        if "val_loss" in self.history:
            axes[0].plot(self.history["val_loss"], label="Val Loss", color="orange")
            
        axes[0].set_xlabel("Iteration")
        axes[0].set_ylabel("Loss")
        axes[0].set_title("Loss during training")
        axes[0].legend()
        axes[0].grid(True)
        
        axes[1].plot(self.history["train_roc_auc"], label="Train ROC-AUC", color="blue")
        
        if "val_roc_auc" in self.history:
            axes[1].plot(self.history["val_roc_auc"], label="Val ROC-AUC", color="orange")
            
        axes[1].set_xlabel("Iteration")
        axes[1].set_ylabel("ROC-AUC")
        axes[1].set_title("ROC-AUC during training")
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.show()
