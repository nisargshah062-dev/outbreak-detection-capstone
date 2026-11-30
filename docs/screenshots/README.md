# Capturing dashboard screenshots

The repository's README embeds genuine model-output plots from `outputs/plots/`. Those are useful visual results, but they are not screenshots of the Streamlit browser interface.

To capture real interface screenshots:

1. Create and activate the project virtual environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Run `python main.py` and wait for the output reports to be generated.
4. Launch `streamlit run dashboard.py`.
5. Open the local Streamlit URL (normally `http://localhost:8501`).
6. Capture the dashboard overview and each tab. On macOS, use `Command + Shift + 4` to capture a selected region, or `Command + Shift + 5` for screenshot controls.
7. Save optimized PNG files in this directory with these names:
   - `dashboard-overview.png`
   - `active-alerts.png`
   - `city-timeline.png`
   - `model-evaluation.png`
   - `diagnostic-playground.png`
8. Add the images to the README using relative Markdown paths such as `![Dashboard overview](docs/screenshots/dashboard-overview.png)`.

Use anonymized/demo data in screenshots. Do not include API keys, personal account details, or identifiable social-post content.
