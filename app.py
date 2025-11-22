import streamlit as st
import pandas as pd
import numpy as np

from typing import List, Tuple, Dict, Optional

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    r2_score,
    mean_absolute_error,
    mean_squared_error,
)
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

import matplotlib.pyplot as plt
import seaborn as sns


# ---------------------------------------------------
# Constants and utilities
# ---------------------------------------------------

LABEL_LEAD_CONVERSION = "is_customer"
LABEL_CHURN = "churned"
LABEL_CLV = "clv_usd"

ID_COLS_DEFAULT = ["lead_id", "account_id"]
POTENTIAL_LABELS = [
    LABEL_LEAD_CONVERSION,
    LABEL_CHURN,
    LABEL_CLV,
    "is_mql",
    "is_sql",
    "opportunity_created",
]


def detect_feature_columns(
    df: pd.DataFrame, extra_exclude: Optional[List[str]] = None
) -> Tuple[List[str], List[str]]:
    exclude_cols = set(ID_COLS_DEFAULT + POTENTIAL_LABELS + (extra_exclude or []))
    feature_cols = [c for c in df.columns if c not in exclude_cols]

    num_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in feature_cols if c not in num_cols]

    return num_cols, cat_cols


def build_preprocessor(numeric_features, categorical_features):
    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )


def get_feature_names_from_column_transformer(ct: ColumnTransformer) -> List[str]:
    feature_names = []
    for name, transformer, cols in ct.transformers_:
        if name == "remainder":
            continue
        if hasattr(transformer, "named_steps"):
            last_step = list(transformer.named_steps.values())[-1]
        else:
            last_step = transformer

        if hasattr(last_step, "get_feature_names_out"):
            try:
                names = last_step.get_feature_names_out(cols)
            except:
                names = last_step.get_feature_names_out()
            feature_names.extend(names)
        else:
            feature_names.extend(cols)
    return feature_names


def safe_confusion_matrix_plot(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)


# ---------------------------------------------------
# Model Training
# ---------------------------------------------------

def train_classification_models(df, label_col, num_cols, cat_cols):
    df_use = df.dropna(subset=[label_col])
    if df_use.empty:
        return {}

    X = df_use[num_cols + cat_cols]
    y = df_use[label_col].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor(num_cols, cat_cols)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }

    results = {}

    for name, model in models.items():
        pipe = Pipeline([("preprocess", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]

        results[name] = {
            "pipeline": pipe,
            "metrics": {
                "accuracy": accuracy_score(y_test, y_pred),
                "precision": precision_score(y_test, y_pred),
                "recall": recall_score(y_test, y_pred),
                "f1": f1_score(y_test, y_pred),
                "roc_auc": roc_auc_score(y_test, y_proba),
            },
            "X_test": X_test,
            "y_test": y_test,
        }

    return results


def train_regression_models(df, label_col, num_cols, cat_cols, customer_filter):
    df_use = df[customer_filter].dropna(subset=[label_col])
    if df_use.empty:
        return {}

    X = df_use[num_cols + cat_cols]
    y = df_use[label_col].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    preprocessor = build_preprocessor(num_cols, cat_cols)

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }

    results = {}

    for name, model in models.items():
        pipe = Pipeline([("preprocess", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, y_pred))

        results[name] = {
            "pipeline": pipe,
            "metrics": {
                "r2": r2_score(y_test, y_pred),
                "mae": mean_absolute_error(y_test, y_pred),
                "rmse": rmse,
            },
            "X_test": X_test,
            "y_test": y_test,
        }

    return results


# ---------------------------------------------------
# Streamlit UI
# ---------------------------------------------------

def main():
    st.title("B2B SaaS AI Lead Scoring, CLV Prediction, Churn Model & Segmentation Studio")

    uploaded_file = st.sidebar.file_uploader("Upload your CSV dataset", type=["csv"])

    if uploaded_file is None:
        st.info("Please upload a dataset to continue.")
        return

    df = pd.read_csv(uploaded_file)

    for col in df.columns:
        if df[col].dropna().isin([0, 1]).all():
            df[col] = df[col].astype(int)

    page = st.sidebar.radio(
        "Navigation",
        [
            "Data Overview",
            "Lead Scoring",
            "CLV Prediction",
            "Churn Prediction",
            "Segmentation",
        ],
    )

    num_cols, cat_cols = detect_feature_columns(df)

    if page == "Data Overview":
        st.subheader("Preview")
        st.dataframe(df.head())

        st.subheader("Summary Stats")
        st.write(df.describe(include="all").T)

        st.subheader("Missing Data")
        st.write(df.isna().sum())

    # ---------------------------------------------------
    # Lead Scoring
    # ---------------------------------------------------
    if page == "Lead Scoring":
        st.header("Lead Scoring Model")

        if st.button("Train Lead Conversion Models"):
            results = train_classification_models(df, LABEL_LEAD_CONVERSION, num_cols, cat_cols)
            st.session_state["lead_models"] = results

            st.subheader("Performance")
            st.write({k: v["metrics"] for k, v in results.items()})

        if "lead_models" in st.session_state:
            model_name = st.selectbox("Choose model for scoring", list(st.session_state["lead_models"].keys()))
            model = st.session_state["lead_models"][model_name]["pipeline"]

            st.subheader("Score a Lead")
            selected_lead = st.selectbox("Select lead index", df.index)
            row = df.loc[selected_lead][num_cols + cat_cols]
            proba = model.predict_proba(pd.DataFrame([row]))[0, 1]
            st.write("Conversion probability:", proba)

    # ---------------------------------------------------
    # CLV Prediction
    # ---------------------------------------------------
    if page == "CLV Prediction":
        st.header("CLV Prediction")

        filter_cond = (df[LABEL_LEAD_CONVERSION] == 1) & (df[LABEL_CLV].notna())

        if st.button("Train CLV Models"):
            results = train_regression_models(df, LABEL_CLV, num_cols, cat_cols, filter_cond)
            st.session_state["clv_models"] = results
            st.write({k: v["metrics"] for k, v in results.items()})

    # ---------------------------------------------------
    # Churn Prediction
    # ---------------------------------------------------
    if page == "Churn Prediction":
        st.header("Churn Prediction")

        customers = df[df[LABEL_LEAD_CONVERSION] == 1]

        if st.button("Train Churn Models"):
            results = train_classification_models(customers, LABEL_CHURN, num_cols, cat_cols)
            st.session_state["churn_models"] = results
            st.write({k: v["metrics"] for k, v in results.items()})

    # ---------------------------------------------------
    # Segmentation
    # ---------------------------------------------------
    if page == "Segmentation":
        st.header("Segmentation")

        k = st.slider("Choose number of clusters", 3, 8, 4)

        preprocessor = build_preprocessor(num_cols, cat_cols)
        X = preprocessor.fit_transform(df[num_cols + cat_cols])

        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(X)

        df["cluster"] = clusters

        st.subheader("Cluster Summary")
        st.dataframe(df.groupby("cluster").mean())

        st.subheader("Cluster Assignments")
        st.dataframe(df[["cluster"] + num_cols + cat_cols])


if __name__ == "__main__":
    main()
