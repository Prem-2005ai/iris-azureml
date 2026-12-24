from pathlib import Path
import shutil
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load the Iris dataset
X, y = load_iris(return_X_y=True, as_frame=True)
X.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

# Split the dataset into training and testing sets
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train and save models for each version
for version, trees in [(1, 50), (2, 100)]:
    try:
        print(f"Training model v{version} with {trees} trees...")
        model = RandomForestClassifier(n_estimators=trees, random_state=42)
        model.fit(Xtrain, ytrain)
        pred = model.predict(Xtest)
        accuracy = accuracy_score(ytest, pred)
        print(f"Model v{version}: accuracy={accuracy:.3f}")

        # Define the output path for the model
        path = Path("outputs") / f"model-v{version}"
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=True)

        # Save the model using MLflow with trusted types
        print(f"Saving model v{version} to {path}...")
        mlflow.sklearn.save_model(
            sk_model=model,
            path=str(path),
            signature=infer_signature(Xtest, pred),
            skops_trusted_types=["sklearn.tree._tree.Tree"]  # Explicitly trust this type
        )
        print(f"Model v{version} saved successfully.")
    except Exception as e:
        print(f"Error occurred while processing model v{version}: {e}")