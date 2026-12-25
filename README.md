# Risk rating

[![tests](https://github.com/rhiray1996/risk-rating/actions/workflows/tests.yml/badge.svg)](https://github.com/rhiray1996/risk-rating/actions/workflows/tests.yml)

How well can a bank rate customer risk when nobody has labeled the risky customers? This project
hides the answer in two simulated bank datasets, rates every customer, then checks the ratings.

**[Try it in your browser](https://rushikeshhiray.com/projects/risk-rating)**

This is a personal project on simulated data. It uses no data or code from any employer.

## Main result

On the Haste data, a score for unusual behavior found 47.8% of the risky customers with no labels at
all. After a review of the most unusual 10% of customers, a model trained on the answers found 80.2%.
On the harder IBM data the same review reached 31.3%, close to the 29.8% from a model trained on
general warning signs with no review.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/chart-dark.svg">
  <img src="docs/chart-light.svg" width="640" alt="Bar chart. Share of risky customers rated high in the Haste data: rating given at sign-up 21.6%, unusual behavior with no labels 47.8%, after reviewing 5% 67.1%, after reviewing 10% 80.2%, if every true answer were known 89.6%.">
</picture>

## Results

Share of risky customers among the 10% rated high. Random choice would find 10%.

| Rating | Haste (115 risky customers) | IBM (2,551 risky customers) |
|---|---|---|
| Rating given at sign-up | 21.6% | not in the data |
| XGBoost trained on warning signs | 25.2% | 29.8% |
| XGBoost trained where both views agree | 23.5% | 28.6% |
| XGBoost trained on unusual behavior | 37.6% | 21.2% |
| Warning signs, used directly | 36.7% | 27.3% |
| Isolation Forest, used directly | 47.8% (39.3% to 56.5%) | 21.6% |
| XGBoost after reviewing the most unusual 5% | 67.1% (59.7% to 75.0%) | 28.0% |
| XGBoost after reviewing the most unusual 10% | 80.2% (73.6% to 86.4%) | 31.3% |
| XGBoost trained on every true answer | 89.6% | 40.0% |

Averages of five runs. Ranges are 95% intervals over customers.

## How the test works

- Haste: build on one institution and rate the customers of the other, then swap.
- IBM: build on a random half of the customers and rate the other half.
- Each kind of customer gets its own model, because normal behavior differs between them.
- The settings of the first comparison were fixed before any result was scored. The review step was
  added after seeing it.

## Giveaways that were removed

- In Haste, about 9 in 10 risky people use domestic wires and about 1 in 100 honest people do. With
  that feature, reviewing 5% appeared to find 78% instead of 67%.
- In IBM, most laundering uses ACH, and almost every payment after 10 September is laundering.

## Run it

Tested with Python 3.14.

```
pip install -r requirements.txt
python -m pytest -q                          # needs no data
python -m customer_risk.experiment haste     # step 1: compare ways of making labels
python -m customer_risk.review haste         # step 2: add a small human review
python -m customer_risk.experiment ibm       # the same on a larger dataset
python -m customer_risk.review ibm
python -m customer_risk.examples             # the customers shown on the website
```

Put the data in `data/`:

- `haste/fintech/` and `haste/credit_union/` from
  https://huggingface.co/datasets/aletheon/aml-synthetic-transactions
- `HI-Small_Trans.csv` as `ibm_trans.csv` and `HI-Small_accounts.csv` as `ibm_accounts.csv`, from
  https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml

## Limits

- All customers are simulated. The scores say nothing about real customers or a real bank.
- The warning signs are general ones from public guidance, not a bank's rules.
- A review is assumed to be always right.
- Risky customers in Haste do little everyday spending, which makes them easier to find.

## Data

- Haste Synthetic AML Transactions. Synthetic data by Bongha Lee, licensed under CC BY 4.0.
  https://github.com/krimbaud96/aletheon-aml-synthetic-data. The 12 customers in
  `results/examples.json` are adapted from it.
- IBM Transactions for Anti Money Laundering, by Altman et al. (2023). License: CDLA-Sharing 1.0.
  https://arxiv.org/abs/2306.16424

The code is under the MIT License. The full data is not included and keeps its own license.
