import json
import joblib
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"
ARTIFACT_DIR.mkdir(exist_ok=True)

FEATURES = {
    "anxiety": {"label": "Anxiety & Nervous Tension", "min": 0, "max": 5, "default": 1},
    "depression": {"label": "Depression & Low Mood", "min": 0, "max": 5, "default": 1},
    "headache_frequency": {"label": "Tension Headaches", "min": 0, "max": 5, "default": 1},
    "sleep_deprivation": {"label": "Sleep Disruptions", "min": 0, "max": 5, "default": 1},
    "academic_workload": {"label": "Academic Study Workload", "min": 0, "max": 5, "default": 2},
    "exam_panic": {"label": "Exam & Assessment Panic", "min": 0, "max": 5, "default": 1},
    "poor_living_condition": {"label": "Living Environment Conditions", "min": 0, "max": 5, "default": 1},
    "lack_of_social_support": {"label": "Social Isolation & Support", "min": 0, "max": 5, "default": 1},
    "peer_competition_pressure": {"label": "Peer Competition Pressure", "min": 0, "max": 5, "default": 1},
    "future_career_worry": {"label": "Career & Placement Anxiety", "min": 0, "max": 5, "default": 2},
    "financial_hardship": {"label": "Financial Strain", "min": 0, "max": 5, "default": 1},
    "physical_exhaustion": {"label": "Physical Exhaustion & Fatigue", "min": 0, "max": 5, "default": 1}
}

CLASSES = ["Low", "Moderate", "High"]


def load_and_harmonize_datasets():
    feature_cols = list(FEATURES.keys())

    # 1. Primary Dataset (1,200 rows)
    df_main = pd.read_csv(BASE_DIR / "StressLevelDataset.csv")
    class_medians = df_main.groupby("stress_level")[feature_cols].median()

    # 2. Secondary Likert Survey (520 rows) -> Clean & align inverted scales
    df_survey = pd.read_csv(BASE_DIR / "student_stress.csv").dropna()
    s_cols = df_survey.columns.tolist()
    harm_survey = pd.DataFrame({
        "sleep_deprivation": (5 - df_survey[s_cols[0]]).clip(0, 5),
        "headache_frequency": df_survey[s_cols[1]].clip(0, 5),
        "peer_competition_pressure": (5 - df_survey[s_cols[2]]).clip(0, 5),
        "academic_workload": df_survey[s_cols[3]].clip(0, 5),
        "lack_of_social_support": (5 - df_survey[s_cols[4]]).clip(0, 5),
        "stress_level": df_survey[s_cols[5]].map({1: 0, 2: 0, 3: 1, 4: 2, 5: 2})
    })
    for col in feature_cols:
        if col not in harm_survey.columns:
            harm_survey[col] = harm_survey["stress_level"].map(class_medians[col]).astype(int)

    # 3. Clinical Mental Health Survey (101 rows) -> Handle missing values & encode categoricals
    df_mh = pd.read_csv(BASE_DIR / "Student Mental health.csv")
    df_mh["Age"] = df_mh["Age"].fillna(df_mh["Age"].median())

    dep = (df_mh["Do you have Depression?"].str.strip() == "Yes").astype(int)
    anx = (df_mh["Do you have Anxiety?"].str.strip() == "Yes").astype(int)
    pan = (df_mh["Do you have Panic attack?"].str.strip() == "Yes").astype(int)

    harm_mh = pd.DataFrame({
        "depression": dep.map({1: 4, 0: 1}),
        "anxiety": anx.map({1: 4, 0: 1}),
        "exam_panic": pan.map({1: 4, 0: 1}),
        "stress_level": (dep + anx + pan).map({0: 0, 1: 1, 2: 2, 3: 2})
    })
    for col in feature_cols:
        if col not in harm_mh.columns:
            harm_mh[col] = harm_mh["stress_level"].map(class_medians[col]).astype(int)

    # Merge all 1,821 records
    unified = pd.concat([
        df_main[feature_cols + ["stress_level"]],
        harm_survey[feature_cols + ["stress_level"]],
        harm_mh[feature_cols + ["stress_level"]]
    ], ignore_index=True)

    return unified


def run_pipeline():
    df = load_and_harmonize_datasets()
    feature_cols = list(FEATURES.keys())
    X, y = df[feature_cols], df["stress_level"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    search_configs = {
        "Random Forest": (
            RandomForestClassifier(random_state=42, class_weight="balanced"),
            {"n_estimators": [100, 200], "max_depth": [None, 10]}
        ),
        "Support Vector Machine (RBF)": (
            SVC(kernel="rbf", probability=True, random_state=42, class_weight="balanced"),
            {"C": [1.0, 5.0]}
        ),
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced"),
            {"C": [0.5, 1.0, 2.0]}
        )
    }

    benchmark = {}
    best_model = None
    best_f1 = -1.0
    best_name = ""

    for name, (estimator, params) in search_configs.items():
        grid = GridSearchCV(estimator, params, cv=5, scoring="f1_weighted", n_jobs=-1)
        grid.fit(X_train, y_train)
        tuned_clf = grid.best_estimator_

        preds = tuned_clf.predict(X_test)
        acc = round(accuracy_score(y_test, preds) * 100, 2)
        prec = round(precision_score(y_test, preds, average="weighted", zero_division=0) * 100, 2)
        rec = round(recall_score(y_test, preds, average="weighted", zero_division=0) * 100, 2)
        f1 = round(f1_score(y_test, preds, average="weighted", zero_division=0) * 100, 2)

        benchmark[name] = {
            "Accuracy (%)": acc,
            "Precision (%)": prec,
            "Recall (%)": rec,
            "F1-Score (%)": f1
        }
        print(f"{name}: Accuracy={acc}%, F1={f1}% (Best Params: {grid.best_params_})")

        if f1 > best_f1:
            best_f1 = f1
            best_model = tuned_clf
            best_name = name

    joblib.dump(best_model, ARTIFACT_DIR / "stress_model.joblib")
    metadata = {
        "best_model": best_name,
        "test_accuracy": benchmark[best_name]["Accuracy (%)"],
        "total_training_records": len(df),
        "classes": CLASSES,
        "features": FEATURES,
        "model_comparison": benchmark
    }
    with open(ARTIFACT_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved {best_name} ({benchmark[best_name]['Accuracy (%)']}% accuracy) on {len(df)} unified records.")


if __name__ == "__main__":
    run_pipeline()