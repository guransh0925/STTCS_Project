# Drift workflow changes

The validation stage now opens a drift workflow once after the validation report is ready.
The preview is read-only and displays mean displacement per frame plus observed cumulative X/Y
against 100 zero-mean Gaussian Brownian simulations. The simulation uses the measured
single-particle displacement standard deviation and the rounded average number of valid
particles per frame.

The user can continue with the original data, or select X, Y, or both and save a separate
`*_drift_corrected.parquet` file. The correction subtracts the cumulative frame-wise mean
particle displacement for the selected coordinate(s). Existing metric analysis continues to
use `orchestrator.corrected_filepath` when one is created, otherwise it uses the original input.

## Smoke test

With the project's `.venv` activated, from the project root run:

```powershell
python -m py_compile core\preprocessor.py orchestrator.py ui\dialogs\drift_dialog.py ui\pages\validation_page.py
python tests\test_drift_workflow.py
```

The synthetic smoke test checks known cumulative drift, a read-only preview, X-only correction,
Y preservation, and output schema/row preservation. Run it before testing on experimental data.

Important limitation: the drift estimator pairs each particle's observations in file order. If the
input has backward frame transitions for a particle, the function raises an error rather than
silently calculating drift. In that case, sort observations chronologically within each particle
and retry. The Brownian comparison is a reference null model, not proof that detected drift is
instrumental or a formal hypothesis test.
