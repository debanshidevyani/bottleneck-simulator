# Bottleneck simulator: Bosch line L0

Streamlit app for the final-year project on dynamic bottleneck identification (Mechanical Engineering, NIT Silchar).
It runs the verified SimPy model of the 7-stage Bosch line, applies the four rule-based detection methods,
and finds the true bottleneck by throughput sensitivity.

## Run on your laptop

1. Install Python 3.10 or newer.
2. Open a terminal in this folder and run:

       pip install -r requirements.txt
       streamlit run app.py

3. The app opens in your browser at http://localhost:8501.

## Files

| File | What it holds |
| --- | --- |
| `app.py` | The app: settings, tabs, charts |
| `engine.py` | The Bosch line set-up (Stage 4 parameters), runs, ground truth |
| `model.py` | The line model and the four methods, copied from the Stage 6 notebook |
| `replay.html` | The line view that plays back a run's event log |

## Checks

- With failures off, `model.py` reproduces Stage 1 exactly (6,945 parts, seed 42).
- The baseline scenario over 23 replications gives the Stage 6 throughput (157.9 parts per hour).
