"""Least-squares support vector regression with a Gaussian kernel."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.utils.validation import check_is_fitted


class LSSVMRegressor(RegressorMixin, BaseEstimator):
    """Fit squared residuals with an unpenalized intercept."""

    def __init__(self, C=1.0, gamma=0.25):
        self.C = C
        self.gamma = gamma

    def fit(self, X, y):
        if not np.isfinite([self.C, self.gamma]).all() or min(self.C, self.gamma) <= 0:
            raise ValueError("C and gamma must be positive and finite.")
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.X_train_ = X.copy()
        kernel = rbf_kernel(X, gamma=self.gamma)
        kernel.flat[::len(X) + 1] += 1.0 / self.C
        # Eliminate the intercept from the augmented LS-SVM system using
        # solves against the positive-definite regularized kernel matrix.
        ones = np.ones(len(X))
        factor = cho_factor(kernel, check_finite=False)
        u, v = cho_solve(factor, np.column_stack((ones, y))).T
        self.intercept_ = float(v.sum() / u.sum())
        self.dual_coef_ = v - self.intercept_ * u
        return self

    def predict(self, X):
        check_is_fitted(self, ("X_train_", "intercept_", "dual_coef_"))
        return rbf_kernel(X, self.X_train_, gamma=self.gamma) @ self.dual_coef_ + self.intercept_
