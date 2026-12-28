# Seeds dataset

**Source:** Charytanowicz, M., et al. (2010). *Seeds* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5H30K

**License:** Creative Commons Attribution 4.0 International (CC BY 4.0).

**Changes:** The original whitespace-separated file was converted to CSV and a header row was added:
`area,perimeter,compactness,length,width,asymmetry,groove,variety`.
No rows were dropped and no values were altered (210 data rows).

## Manual workflow

Headless Chromium verified both activations, a prediction, rollback to the original digest, and release refusal at cutoff 1.

1. Open **Custom CSV model**.
2. Select `seeds.csv`.
3. Keep the default 7 feature columns and label `variety`. Set cutoff to `0.65`.
4. Click **Train and evaluate**.
5. Check the gate result. If it passes, **activate** the model.
6. Repeat with cutoff `0.70`, then **roll back** to the previous model.
7. Try cutoff `1`. Release should be refused.
