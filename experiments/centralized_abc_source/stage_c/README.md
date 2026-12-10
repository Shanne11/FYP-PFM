# Stage C Current — v1

This folder contains the latest post-response gating, pre-response query selection, grouped out-of-fold learned-benefit and offline replay code.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe run_stage_c_offline_replay.py --preflight-only
.\.venv\Scripts\python.exe verify_stage_c_results.py
```

Empirical evaluation remains blocked. Stage C must not run a genuine evaluation until approved Stage B data, genuine notes and independent reference labels are present and verified.

