"""Context-aware application recommender using scikit-learn and pandas."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder


class ContextRecommender:
    """Predicts top applications to launch based on hour, day of week, and workspace mode."""

    def __init__(self) -> None:
        self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.model = RandomForestClassifier(n_estimators=80, random_state=42)
        self.is_fitted = False
        self.classes_: list[str] = []

    def fit(self, history_df: pd.DataFrame) -> None:
        """Train the classifier on historical launch logs."""
        if history_df.empty or len(history_df) < 3:
            self.is_fitted = False
            return

        features = history_df[["hour", "day_of_week", "workspace_mode"]].copy()
        features["hour_bucket"] = (features["hour"] // 4).astype(str)
        features["day_of_week"] = features["day_of_week"].astype(str)
        features["workspace_mode"] = features["workspace_mode"].astype(str)

        X_cat = self.encoder.fit_transform(features[["hour_bucket", "day_of_week", "workspace_mode"]])
        X_num = features[["hour"]].to_numpy(dtype=float)
        X = np.hstack([X_cat, X_num])

        y = history_df["app_name"].astype(str).to_numpy()
        if len(np.unique(y)) < 2:
            self.is_fitted = False
            return

        self.model.fit(X, y)
        self.classes_ = list(self.model.classes_)
        self.is_fitted = True

    def predict_top_apps(
        self,
        hour: int,
        day_of_week: int,
        workspace_mode: str,
        fallback_apps: list[dict],
        top_k: int = 3,
    ) -> list[tuple[str, float]]:
        """Return (app_name, confidence_score) pairs for the current context."""
        if not self.is_fitted:
            ranked = sorted(
                fallback_apps,
                key=lambda a: (a.get("pinned", False), a.get("launch_count", 0)),
                reverse=True,
            )
            total = sum(max(1, a.get("launch_count", 1)) for a in ranked[:top_k]) or 1
            return [
                (a["name"], round(max(1, a.get("launch_count", 1)) / total, 2))
                for a in ranked[:top_k]
            ]

        row = pd.DataFrame(
            [{
                "hour_bucket": str(hour // 4),
                "day_of_week": str(day_of_week),
                "workspace_mode": str(workspace_mode),
                "hour": float(hour),
            }]
        )
        X_cat = self.encoder.transform(row[["hour_bucket", "day_of_week", "workspace_mode"]])
        X = np.hstack([X_cat, row[["hour"]].to_numpy(dtype=float)])

        probs = self.model.predict_proba(X)[0]
        pairs = sorted(zip(self.classes_, probs), key=lambda x: x[1], reverse=True)
        return [(name, round(float(score), 2)) for name, score in pairs[:top_k]]
