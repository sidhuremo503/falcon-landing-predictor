# Falcon 9 Landing Predictor

Estimates whether a Falcon 9 booster will land successfully.

**Live app:** https://falcon-landing-predictor-ncdkysduxzacqvvp8y6dhu.streamlit.app/

## What it does
- Collects 715 Falcon 9 launches (up to 19 December 2026) from Launch Library 2
- Explores landing success by year, orbit, landing type and reuse
- Compares four models against an "always success" baseline
- Explains logistic regression with SHAP# Falcon 9 Landing Predictor

Estimates whether a Falcon 9 booster will land successfully.

**Live app:** https://falcon-landing-predictor-ncdkysduxzacqvvp8y6dhu.streamlit.app/

## What it does
- Collects 715 Falcon 9 launches (up to 19 December 2026) from Launch Library 2
- Trains and compares five models against an "always success" baseline
- Uses SHAP values to explain feature importance
- Serves estimates in a Streamlit app
- **Uses XGBoost with class weighting to handle the imbalanced failure dataset**

## Results
676 drone ship and land landings, of which only 11 failed (5-fold cross-validation, time-aware).

| Model | Failures caught | False alarms |
|---|---|---|
| Always says success | 0 of 11 | 0 |
| Logistic regression | 7 of 11 | 72 |
| Random forest | 3 of 11 | 40 |
| SVM | 3 of 11 | 74 |
| XGBoost (tuned) | 5 of 11 | 12 |

![Success rate by year](charts/success_by_year.png)
![SHAP summary](charts/shap_summary.png)

## Model Details
- The primary model uses **XGBoost** with `scale_pos_weight=5.5` to account for the class imbalance (55× more successes than failures).
- Models are trained using **5-fold time-aware cross-validation** (training on earlier launches, testing on later ones).
- SHAP values explain which features (year, flight number, orbit type, etc.) drive each prediction.

## Limitations
- With only 11 failures in the dataset, results are not reliable enough for real decisions.
- Temporal validation is limited by the small number of failures across the dataset.
- SHAP shows what the model uses, not what physically causes failures.
- Predictions are only as good as the historical data allows.

## Run it locally
    pip install -r requirements.txt
    python data_collectors.py
    streamlit run app.py
    
- Serves estimates in a Streamlit app

## Results
676 drone ship and land landings, of which only 11 failed (5-fold cross-validation).

| Model | Failures caught | False alarms |
|---|---|---|
| Always says success | 0 of 11 | 0 |
| Logistic regression | 7 of 11 | 72 |
| Random forest | 3 of 11 | 40 |
| SVM | 3 of 11 | 74 |
| XGBoost | 3 of 11 | 16 |

![Success rate by year](charts/success_by_year.png)
![SHAP summary](charts/shap_summary.png)

## Limitations
- With only 11 failures, the results are not reliable enough for real decisions.
- The folds mix years, so this does not test how well the model predicts future launches.
- SHAP shows what the model uses, not what causes failures.
- The app uses unweighted logistic regression, so its model differs from the one in the table.

## Run it locally
    pip install -r requirements.txt
    python data_collectors.py
    streamlit run app.py
    
