import joblib
import json
import mlflow
import tempfile
import mlflow.sklearn
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (f1_score, precision_score, recall_score, roc_auc_score,classification_report, ConfusionMatrixDisplay, accuracy_score)

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("iris-model-zoo")

iris = datasets.load_iris()
X, y = iris.data, iris.target
print(X.shape, y.shape)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 28)
print("Train size: ", len(X_train), len(y_train))
print("Test size: ", len(X_test), len(y_test))

models = {
    "Random forest": RandomForestClassifier(random_state=28),
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression()),
    "SVM": make_pipeline(StandardScaler(), SVC(probability=True, random_state=28)),
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier()),

}

results = []

for name, model in models.items():
    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tag("version", "v1.0.0")
        mlflow.log_param("model_name", name)
        classifier = model.steps[-1][1] if hasattr(model, "steps") else model
        mlflow.log_params(classifier.get_params())


        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "f1_macro": f1_score(y_test, y_pred, average="macro"),
            "precision_macro": precision_score(y_test, y_pred, average="macro"),
            "recall_macro": recall_score(y_test, y_pred, average="macro"),
        }
        if hasattr(model, "predict_proba"):
            metrics["roc_auc"] = roc_auc_score(y_test, model.predict_proba(X_test), multi_class="ovr", average="macro") #ovr - one versus rest, can also be ovo - one versus one
        mlflow.log_metrics(metrics)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            fig, ax = plt.subplots()
            ConfusionMatrixDisplay.from_predictions(
                y_test, y_pred, display_labels=iris.target_names, ax=ax
            )
            ax.set_title(name)
            fig.savefig(tmp_path / "confusion_matrix.png", bbox_inches="tight")
            plt.close(fig)
            mlflow.log_artifact(str(tmp_path / "confusion_matrix.png"))

            report = classification_report(y_test, y_pred, target_names=iris.target_names)
            (tmp_path / "classification_report.txt").write_text(report)
            mlflow.log_artifact(str(tmp_path / "classification_report.txt"))

            joblib.dump(model, tmp_path / "model.joblib")
            mlflow.log_artifact(str(tmp_path / "model.joblib"))



        mlflow.sklearn.log_model(
            model,
            name="model",
            skops_trusted_types=[
                "sklearn.tree._tree.Tree",
                "sklearn.neighbors._kd_tree.KDTree",
                "sklearn.metrics._dist_metrics.EuclideanDistance64",
            ],
        )

        results.append({
            "name": name,
            "model": model,
            "metrics": metrics,
            "run_id": run.info.run_id,
            "model_uri": f"runs:/{run.info.run_id}/model",
        })

        print(name, metrics)

best = max(results, key=lambda x: x["metrics"]["f1_macro"])

registered = mlflow.register_model(best["model_uri"], "IrisModel")
print("\nBest model: ", best["name"])
print("F1 macro: ", best["metrics"]["f1_macro"])
print("Registered model: ", registered.name, "version: ", registered.version)

app_dir = Path("app")
app_dir.mkdir(exist_ok=True)

joblib.dump(best["model"], app_dir / "model.joblib")

meta = {
    "best_model": best["name"],
    "metrics":{
        "accuracy": best["metrics"]["accuracy"],
        "f1_macro": best["metrics"]["f1_macro"],
    },
    "mlflow_run_id": best["run_id"],
    "version": "v1.0.0",
}
(app_dir/"model_meta.jason").write_text(json.dumps(meta, indent=2))

loaded = joblib.load(app_dir / "model.joblib")