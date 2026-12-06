# Bottleneck Detection Simulator - Bosch Line L0

Final year project (Mechanical Engineering, NIT Silchar).
SimPy simulation of the 7 stage Bosch line L0 with 4 bottleneck detection methods
(utilisation, queue length, active period, turning point) and a ground truth based on throughput sensitivity.

## How to run

```
pip install -r requirements.txt
streamlit run app.py
```

## Files

- `model.py` - line model and detection methods (same as stage 6 notebook)
- `engine.py` - Bosch line parameters, runs, ground truth
- `app.py` - streamlit app

Check: baseline with 23 replications (seed 70000 onwards) gives 157.9 parts/h, same as stage 6.
