import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.datasets import fetch_california_housing
from xgboost import XGBRegressor
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# 1. Gaussian Process Regression Model
# ============================================================

def rbf_kernel(X1, X2, length_scale=1.0, sigma_f=1.0):
    """Radial Basis Function kernel."""
    sqdist = np.sum(X1*2, 1).reshape(-1, 1) + np.sum(X2*2, 1) - 2 * np.dot(X1, X2.T)
    return sigma_f*2 * np.exp(-0.5 / length_scale*2 * sqdist)


class GaussianProcessRegressor:
    def _init_(self, kernel=rbf_kernel, noise=1e-8, length_scale=1.0, sigma_f=1.0):
        self.kernel = kernel
        self.noise = noise
        self.length_scale = length_scale
        self.sigma_f = sigma_f

    def fit(self, X_train, y_train):
        self.X_train = np.array(X_train)
        self.y_train = np.array(y_train)
        K = self.kernel(self.X_train, self.X_train, self.length_scale, self.sigma_f)
        self.K = K + self.noise * np.eye(len(self.X_train))
        self.K_inv = np.linalg.inv(self.K)

    def predict(self, X_s):
        X_s = np.array(X_s)
        K_s = self.kernel(self.X_train, X_s, self.length_scale, self.sigma_f)
        K_ss = self.kernel(X_s, X_s, self.length_scale, self.sigma_f) + 1e-8 * np.eye(len(X_s))

        mu = K_s.T.dot(self.K_inv).dot(self.y_train)
        cov = K_ss - K_s.T.dot(self.K_inv).dot(K_s)
        return mu, np.diag(cov)


# ============================================================
# 2. Acquisition Functions (EI + UCB)
# ============================================================

def expected_improvement(X, gp, y_best, xi=0.01):
    mu, var = gp.predict(X)
    sigma = np.sqrt(var)

    Z = (mu - y_best - xi) / sigma
    ei = (mu - y_best - xi) * norm.cdf(Z) + sigma * norm.pdf(Z)
    ei[sigma == 0] = 0
    return ei


def upper_confidence_bound(X, gp, beta=2.0):
    mu, var = gp.predict(X)
    sigma = np.sqrt(var)
    return mu + beta * sigma


# ============================================================
# 3. Objective Function: Train XGBoost → Return Validation Loss
# ============================================================

def objective(params, X_train, X_val, y_train, y_val):
    max_depth, learning_rate = params
    model = XGBRegressor(
        max_depth=int(max_depth),
        learning_rate=float(learning_rate),
        n_estimators=100,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric='rmse'
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_val)
    return mean_squared_error(y_val, preds)


# ============================================================
# 4. Bayesian Optimization Loop
# ============================================================

def bayesian_optimization(acq="EI", iterations=20):
    # Search space
    bounds = np.array([[2, 10], [0.01, 0.3]])  # max_depth, learning_rate

    # Load dataset
    data = fetch_california_housing()
    X_train, X_val, y_train, y_val = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42
    )

    # Initial random samples
    X_sample = np.random.uniform(bounds[:, 0], bounds[:, 1], size=(5, 2))
    y_sample = np.array([objective(x, X_train, X_val, y_train, y_val) for x in X_sample])

    gp = GaussianProcessRegressor()

    best_scores = []

    for i in range(iterations):
        gp.fit(X_sample, y_sample)

        # Acquisition maximization
        def min_acq(x):
            x = np.array(x).reshape(1, -1)
            if acq == "EI":
                return -expected_improvement(x, gp, np.min(y_sample))
            else:
                return -upper_confidence_bound(x, gp)

        x_init = np.random.uniform(bounds[:, 0], bounds[:, 1], size=(5, 2))
        best_x = None
        best_val = float("inf")

        for x0 in x_init:
            sol = minimize(min_acq, x0=x0, bounds=bounds)
            if sol.fun < best_val:
                best_val = sol.fun
                best_x = sol.x

        # Evaluate candidate
        y_new = objective(best_x, X_train, X_val, y_train, y_val)

        X_sample = np.vstack([X_sample, best_x])
        y_sample = np.append(y_sample, y_new)

        best_scores.append(np.min(y_sample))
        print(f"Iteration {i+1}/{iterations}, Best Score: {best_scores[-1]:.4f}")

    best_params = X_sample[np.argmin(y_sample)]
    return best_params, np.min(y_sample), best_scores


# ============================================================
# 5. Random Search Baseline
# ============================================================

def random_search(iterations=20):
    bounds = np.array([[2, 10], [0.01, 0.3]])

    data = fetch_california_housing()
    X_train, X_val, y_train, y_val = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42
    )

    best_scores = []
    best_score = float("inf")

    for i in range(iterations):
        params = np.random.uniform(bounds[:, 0], bounds[:, 1], size=2)
        score = objective(params, X_train, X_val, y_train, y_val)

        best_score = min(best_score, score)
        best_scores.append(best_score)

        print(f"[Random Search] Iteration {i+1}/{iterations}, Best Score: {best_score:.4f}")

    return best_score, best_scores


# ============================================================
# 6. Run Full Experiment
# ============================================================

if _name_ == "_main_":

    print("\n===== Running Bayesian Optimization (EI) =====")
    best_params_ei, best_score_ei, conv_ei = bayesian_optimization(acq="EI", iterations=20)

    print("\n===== Running Bayesian Optimization (UCB) =====")
    best_params_ucb, best_score_ucb, conv_ucb = bayesian_optimization(acq="UCB", iterations=20)

    print("\n===== Running Random Search =====")
    best_rs, conv_rs = random_search(iterations=20)

    print("\n\n==== FINAL RESULTS ====")
    print("Best EI Params:", best_params_ei, "Score:", best_score_ei)
    print("Best UCB Params:", best_params_ucb, "Score:", best_score_ucb)
    print("Random Search Score:", best_rs)
