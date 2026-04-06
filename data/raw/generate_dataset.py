"""
Generates a synthetic loan approval dataset matching the schema of the Kaggle
'Loan Approval Prediction' dataset by architsharma01.

Run once to bootstrap the project when the real CSV is not available:
    python data/raw/generate_dataset.py

To use the actual dataset, download it from Kaggle:
    https://www.kaggle.com/datasets/architsharma01/loan-approval-prediction-dataset
and place `loan_approval_dataset.csv` in data/raw/.
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N = 4269
OUT = Path(__file__).parent / "loan_approval_dataset.csv"


def main() -> None:
    rng = np.random.default_rng(SEED)

    cibil_score = rng.integers(300, 901, size=N)
    income_annum = rng.integers(200_000, 9_800_001, size=N)
    loan_amount = rng.integers(300_000, 39_500_001, size=N)
    loan_term = rng.choice([12, 24, 36, 48, 60, 120, 180, 240, 360], size=N)
    res_assets = rng.integers(0, 29_000_001, size=N)
    com_assets = rng.integers(0, 19_000_001, size=N)
    lux_assets = rng.integers(0, 9_000_001, size=N)
    bank_assets = rng.integers(0, 14_500_001, size=N)
    education = rng.choice(["Graduate", "Not Graduate"], size=N, p=[0.65, 0.35])
    self_employed = rng.choice(["Yes", "No"], size=N, p=[0.30, 0.70])

    # Approval logic: higher score, higher income, lower loan-to-income ratio → more likely approved
    score_norm = (cibil_score - 300) / 600
    income_norm = np.clip(income_annum / 9_800_000, 0, 1)
    ratio = np.clip(loan_amount / (income_annum + 1), 0, 20) / 20
    edu_bonus = np.where(education == "Graduate", 0.05, 0.0)
    logit = -1.5 + 4.5 * score_norm + 0.8 * income_norm - 1.2 * ratio + edu_bonus
    prob_approve = 1 / (1 + np.exp(-logit))
    loan_status = np.where(rng.random(N) < prob_approve, "Approved", "Rejected")

    df = pd.DataFrame(
        {
            "loan_id": range(1, N + 1),
            "no_of_dependents": rng.integers(0, 6, size=N),
            "education": education,
            "self_employed": self_employed,
            "income_annum": income_annum,
            "loan_amount": loan_amount,
            "loan_term": loan_term,
            "cibil_score": cibil_score,
            "residential_assets_value": res_assets,
            "commercial_assets_value": com_assets,
            "luxury_assets_value": lux_assets,
            "bank_asset_value": bank_assets,
            "loan_status": loan_status,
        }
    )

    df.to_csv(OUT, index=False)
    approved = (df["loan_status"] == "Approved").sum()
    print(f"Saved {N} rows to {OUT}")
    print(f"Approval rate: {approved / N:.1%} ({approved}/{N})")


if __name__ == "__main__":
    main()
