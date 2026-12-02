import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.datasets import make_regression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

from mlops_phase1.logger import get_logger

logger = get_logger(__name__)

# 1. Tracking server aur experiment set karo
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("housing-price-prediction")


def train_and_track(n_estimators: int = 100, max_depth: int = 6) -> None:
    X, y = make_regression(n_samples=500, n_features=5, noise=10.0, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    with mlflow.start_run(run_name=f"rf_d{max_depth}_n{n_estimators}"):
        # 2. Hyperparameters log karo
        params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "random_state": 42,
        }
        mlflow.log_params(params)

        # 3. Model train aur predict karo
        model = RandomForestRegressor(**params)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        # 4. Metrics log karo
        rmse = root_mean_squared_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        mlflow.log_metrics({"rmse": rmse, "r2": r2})

        # 5. Signature ke saath model artifact log karo
        signature = infer_signature(X_train, preds)
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=signature,
            input_example=X_train[:2],
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        # 6. Extra context ke liye tags
        mlflow.set_tags({"owner": "nikil", "stage": "dev"})
        logger.info("Run logged! RMSE: %.2f, R2: %.3f", rmse, r2)


if __name__ == "__main__":
    train_and_track(n_estimators=100, max_depth=5)
    train_and_track(n_estimators=200, max_depth=10)
