# Data Analytics Studio

A Streamlit data analytics tool for CSV files.

## Features

1. Upload CSV datasets
2. Preview uploaded data
3. View dataset summary metrics
4. Detect missing values
5. Remove duplicate rows
6. Fill or drop missing values
7. Filter rows from the sidebar
8. View numeric and categorical statistics
9. Create line, bar, area, scatter, histogram, correlation, and box-summary charts
10. Explore individual columns
11. Export the filtered dataset as CSV

## Requirements

- Python 3.10 or newer
- Streamlit
- Pandas
- NumPy

Install dependencies:

```powershell
py -3 -m pip install -r requirements.txt
```

## Run

Use one of these options from the project folder.

```powershell
py -3 -m streamlit run app.py
```

Or double-click:

```text
run_app.bat
```

Or in VS Code:

1. Open Run and Debug.
2. Select `Run Streamlit App`.
3. Press Start Debugging.

Then open:

```text
http://localhost:8501
```
