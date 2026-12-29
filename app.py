"""
Smart Application Launcher — Local Streamlit app with search, pinning,
safe command/URL execution, ML context recommendations, and usage analytics.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from launcher_utils import (
    append_launch_log,
    generate_synthetic_history,
    launch_target,
    load_apps,
    load_history,
    save_apps,
)
from recommender import ContextRecommender

BASE_DIR = Path(__file__).resolve().parent
APPS_PATH = BASE_DIR / "data" / "apps.json"
HISTORY_PATH = BASE_DIR / "data" / "launch_history.csv"

st.set_page_config(page_title="Smart Application Launcher", page_icon="🚀", layout="wide")


def main() -> None:
    """Render the Smart Application Launcher UI."""
    st.title("🚀 Smart Application Launcher")
    st.caption("Local, open-source launcher with ML-powered context suggestions and usage telemetry.")

    apps = load_apps(APPS_PATH)
    history_df = load_history(HISTORY_PATH)

    # Sidebar controls: workspace context, dry-run safety, and synthetic data generator
    with st.sidebar:
        st.header("Context & Safety")
        workspace_mode = st.selectbox(
            "Workspace Mode",
            ["Coding", "ML Research", "DevOps", "Writing"],
            index=0,
        )
        hour_override = st.slider("Current Hour (24h)", 0, 23, datetime.now().hour)
        day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        day_label = st.selectbox("Day of Week", day_names, index=datetime.now().weekday())
        day_idx = day_names.index(day_label)

        dry_run = st.toggle(
            "Dry-Run Mode (Safe Preview)",
            value=True,
            help="When enabled, launches are logged and simulated without spawning OS processes.",
        )

        st.divider()
        if st.button("Generate Synthetic History (60 rows)", use_container_width=True):
            history_df = generate_synthetic_history(apps, HISTORY_PATH, n_rows=60)
            st.success("Generated 60 synthetic launch records.")
            st.rerun()

    # Train ML recommender on available launch history
    recommender = ContextRecommender()
    recommender.fit(history_df)
    top_recs = recommender.predict_top_apps(
        hour=hour_override,
        day_of_week=day_idx,
        workspace_mode=workspace_mode,
        fallback_apps=apps,
        top_k=3,
    )

    tab_launcher, tab_manage, tab_analytics = st.tabs(["Launcher", "Manage Apps", "Analytics"])

    # --- TAB 1: LAUNCHER ---
    with tab_launcher:
        st.subheader("Recommended for Your Current Context")
        rec_cols = st.columns(3)
        app_lookup = {a["name"]: a for a in apps}
        for idx, (rec_name, score) in enumerate(top_recs):
            with rec_cols[idx]:
                st.metric(label=f"#{idx + 1} {rec_name}", value=f"{int(score * 100)}% match")
                if rec_name in app_lookup and st.button(f"Launch {rec_name}", key=f"rec_{rec_name}"):
                    target_app = app_lookup[rec_name]
                    ok, msg = launch_target(target_app, dry_run=dry_run)
                    target_app["launch_count"] = int(target_app.get("launch_count", 0)) + 1
                    save_apps(APPS_PATH, apps)
                    append_launch_log(HISTORY_PATH, rec_name, target_app.get("category", "Utilities"), workspace_mode)
                    (st.success if ok else st.warning)(msg)

        st.divider()

        # Search & category filter
        c1, c2, c3 = st.columns([3, 2, 1])
        query = c1.text_input("Search apps by name, tag, or command", placeholder="e.g. python, docker, notes")
        categories = ["All"] + sorted({a.get("category", "Utilities") for a in apps})
        selected_cat = c2.selectbox("Category", categories)
        pinned_only = c3.checkbox("Pinned only")

        filtered = []
        q = query.strip().lower()
        for app in apps:
            haystack = f"{app.get('name','')} {app.get('tags','')} {app.get('command','')}".lower()
            if q and q not in haystack:
                continue
            if selected_cat != "All" and app.get("category") != selected_cat:
                continue
            if pinned_only and not app.get("pinned", False):
                continue
            filtered.append(app)

        # Sort pinned apps first, then by launch count
        filtered.sort(key=lambda a: (not a.get("pinned", False), -int(a.get("launch_count", 0))))

        st.subheader(f"Applications ({len(filtered)})")
        if not filtered:
            st.info("No matching applications found. Add one in the **Manage Apps** tab.")
        else:
            for app in filtered:
                with st.container(border=True):
                    col_info, col_actions = st.columns([4, 2])
                    with col_info:
                        pin_badge = "📌 " if app.get("pinned") else ""
                        st.markdown(f"**{pin_badge}{app['name']}** · `{app.get('category', 'Utilities')}`")
                        target_desc = app.get("command") or app.get("url") or "No target"
                        st.caption(f"Target: `{target_desc}` | Tags: {app.get('tags', '-')} | Launches: {app.get('launch_count', 0)}")
                    with col_actions:
                        b1, b2 = st.columns(2)
                        if b1.button("Launch", key=f"launch_{app['id']}", use_container_width=True):
                            ok, msg = launch_target(app, dry_run=dry_run)
                            app["launch_count"] = int(app.get("launch_count", 0)) + 1
                            save_apps(APPS_PATH, apps)
                            append_launch_log(
                                HISTORY_PATH,
                                app["name"],
                                app.get("category", "Utilities"),
                                workspace_mode,
                            )
                            (st.success if ok else st.warning)(msg)
                        pin_label = "Unpin" if app.get("pinned") else "Pin"
                        if b2.button(pin_label, key=f"pin_{app['id']}", use_container_width=True):
                            app["pinned"] = not bool(app.get("pinned", False))
                            save_apps(APPS_PATH, apps)
                            st.rerun()

    # --- TAB 2: MANAGE APPS ---
    with tab_manage:
        st.subheader("Add New Application")
        with st.form("add_app_form", clear_on_submit=True):
            name = st.text_input("App Name*")
            category = st.selectbox("Category", ["Development", "Data Science", "DevOps", "Productivity", "Utilities"])
            command = st.text_input("CLI Command / Executable (optional)", placeholder="e.g. code, python3")
            url = st.text_input("URL (optional)", placeholder="https://example.com")
            tags = st.text_input("Tags (comma-separated)", placeholder="editor, ai, notes")
            pinned = st.checkbox("Pin to top")
            submitted = st.form_submit_button("Save Application")

            if submitted:
                if not name.strip():
                    st.error("App Name is required.")
                else:
                    apps.append({
                        "id": f"app-{uuid.uuid4().hex[:8]}",
                        "name": name.strip(),
                        "category": category,
                        "command": command.strip(),
                        "url": url.strip(),
                        "tags": tags.strip(),
                        "pinned": pinned,
                        "launch_count": 0,
                        "avg_session_min": 30,
                    })
                    save_apps(APPS_PATH, apps)
                    st.success(f"Added **{name.strip()}**.")
                    st.rerun()

        st.divider()
        st.subheader("Current Registry")
        if apps:
            st.dataframe(pd.DataFrame(apps)[["name", "category", "command", "url", "pinned", "launch_count"]], use_container_width=True)

    # --- TAB 3: ANALYTICS ---
    with tab_analytics:
        st.subheader("Usage Telemetry")
        hist = load_history(HISTORY_PATH)
        if hist.empty:
            st.info("No launch history yet. Launch an app or generate synthetic history in the sidebar.")
        else:
            m1, m2, m3 = st.columns(3)
            m1.metric("Total Launches", len(hist))
            m2.metric("Unique Apps", hist["app_name"].nunique())
            m3.metric("Avg Session (min)", round(pd.to_numeric(hist["duration_min"], errors="coerce").mean(), 1))

            chart_left, chart_right = st.columns(2)
            with chart_left:
                st.markdown("**Launches by Application**")
                st.bar_chart(hist["app_name"].value_counts())
            with chart_right:
                st.markdown("**Launches by Workspace Mode**")
                st.bar_chart(hist["workspace_mode"].value_counts())

            st.markdown("**Recent Launch Logs**")
            st.dataframe(hist.tail(20).iloc[::-1], use_container_width=True)


if __name__ == "__main__":
    main()
