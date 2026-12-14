
import joblib
import shap
import matplotlib.pyplot as plt

from config import DATA_PATH, REPORT_DIR
from data_utils import load_dataset, prepare_xy

# 1. Load our trained model
bundle = joblib.load(
    "models/predictive_maintenance_model.joblib"
)

pipeline = bundle["pipeline"]

print("Model loaded:", bundle["model_name"])

# 2. Load data
df = load_dataset()
X, y = prepare_xy(df)

# 3. Select a sample for explanation
X_sample = X.sample(500, random_state=42)

# 4. Transform data using trained preprocessing
preprocessor = pipeline.named_steps["preprocessor"]
model = pipeline.named_steps["model"]

X_transformed = preprocessor.transform(X_sample)

# 5. Get transformed feature names
feature_names = preprocessor.get_feature_names_out()

# 6. Calculate SHAP values
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_transformed)

# 7. Global explanation
shap.summary_plot(
    shap_values,
    X_transformed,
    feature_names=feature_names,
    show=False
)

plt.tight_layout()
plt.savefig(
    "reports/shap_summary.png",
    dpi=160,
    bbox_inches="tight"
)

plt.close()

print("SHAP explanation completed!")
print("Saved: reports/shap_summary.png")
