# Prodigy Data Science Internship Tasks

This workspace contains five end-to-end data science tasks covering data preprocessing, exploratory analysis, machine learning, natural language processing, and visualization.

## Overview

Each task is organized in its own folder and includes:
- a Python script for analysis or modeling,
- a dedicated requirements file,
- a separate virtual environment,
- generated output files such as charts and reports.

## Task Summary

| Task | Focus | Main Library/Technique |
| --- | --- | --- |
| Task1 | Data processing with CSV/XML datasets | Pandas, NumPy, lxml |
| Task2 | Titanic dataset EDA | Pandas, NumPy, Matplotlib |
| Task3 | Bank marketing classification | Scikit-learn, Pandas, Matplotlib |
| Task4 | Twitter sentiment analysis | Pandas, Matplotlib, WordCloud |
| Task5 | Traffic accident analysis | Pandas, NumPy, Matplotlib |

## Project Structure

- Task1/ - Data processing and dataset handling
- Task2/ - Titanic exploratory data analysis and visualization
- Task3/ - Decision tree classifier for bank marketing
- Task4/ - Sentiment analysis on Twitter-style data
- Task5/ - Traffic accident pattern analysis and visualization

## Environment Setup

Each task folder contains its own virtual environment and dependency file:

- Task1/.venv + Task1/requirements.txt
- Task2/.venv + Task2/requirements.txt
- Task3/.venv + Task3/requirements.txt
- Task4/.venv + Task4/requirements.txt
- Task5/.venv + Task5/requirements.txt

## Running the Tasks

### Task 1
```powershell
cd E:\prodigy\Task1
.\.venv\Scripts\Activate.ps1
python .\your_script.py
```

### Task 2
```powershell
cd E:\prodigy\Task2
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe .\eda_titanic.py
```

### Task 3
```powershell
cd E:\prodigy\Task3
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe .\decision_tree_bank.py
```

### Task 4
```powershell
cd E:\prodigy\Task4
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe .\sentiment_analysis.py
```

### Task 5
```powershell
cd E:\prodigy\Task5
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe .\traffic_accident_analysis.py
```

## Notes

- The scripts are configured to locate their input data files from the workspace layout automatically.
- Output plots and generated files are saved in the corresponding task folders.
- To install dependencies manually for any task, use:

```powershell
cd E:\prodigy\Task2
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Result

These tasks provide a complete portfolio of practical Python-based data science workflows, from data loading and cleaning to visualization and modeling.
