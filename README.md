# Smart Application Launcher

A local, open-source application launcher built with Python and Streamlit. It combines quick search, pinning, safe URL/CLI launching, a `scikit-learn` context recommender, and usage analytics with zero paid APIs or subscriptions.

## Features
- **Instant Filtering & Pinning**: Search apps by name, tags, or command; filter by category or pinned status.
- **ML Context Recommendations**: Uses a `RandomForestClassifier` trained on launch history (hour, day of week, workspace mode) to suggest top apps.
- **Safe Launching**: Supports a **Dry-Run Mode** by default, and uses `shlex.split` without `shell=True` for local executables.
- **App Registry Management**: Add new applications and persist them to `data/apps.json`.
- **Usage Analytics & Synthetic Data**: View launch distributions and generate synthetic history logs in one click.

## Tech Stack
- Python 3.10+
- Streamlit
- pandas, NumPy
- scikit-learn

## Project Structure
```text
smart_app_launcher/
├── app.py
├── launcher_utils.py
├── recommender.py
├── requirements.txt
├── README.md
└── data/
    ├── apps.json
    └── launch_history.csv
```

## Setup & Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
