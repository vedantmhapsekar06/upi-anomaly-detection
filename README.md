# UPI anomaly detection

Upload a UPI statement and see which payments don't fit your usual pattern, and why.

![Dashboard with alert counts and a timeline of every payment](reports/figures/dashboard.png)

## Dashboard

Every flagged payment comes with its reasons:

![Flagged payments with the reasons for each](reports/figures/flagged.png)

A summary of the statement itself:

![Spending totals, monthly spending and top payees](reports/figures/spending.png)

How well the detector did in testing:

![Precision, recall and comparison with simpler methods](reports/figures/model_numbers.png)

The screenshots use the made-up statement in `sample_data/`.

## What counts as an anomaly

A payment that is unusual **for that person**, compared with the rest of their own payments:

| Kind | Example |
|---|---|
| Unusual amount | Far above your normal spending |
| Odd hour | 3 am, when you never pay anyone |
| New payee | A large payment to someone you have never paid |
| Burst | Many payments within minutes |

An anomaly is not the same as fraud. It is a payment worth a second look.

## Run it

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe server.py
```

Then open http://localhost:8531.

Trained models are included. To rebuild everything:

```powershell
.\.venv\Scripts\python.exe scripts/1_make_data.py            # simulate users, inject anomalies, build features
.\.venv\Scripts\python.exe scripts/2_eda.py                  # charts and feature analysis
.\.venv\Scripts\python.exe scripts/3_train.py full           # then again with: date_only
.\.venv\Scripts\python.exe scripts/4_evaluate.py full        # then again with: date_only
.\.venv\Scripts\python.exe scripts/5_unfamiliar.py           # anomaly kinds the model never saw
.\.venv\Scripts\python.exe -m pytest
```

## Data

PaySim was the obvious choice, but almost every PaySim customer appears once, so there is no "normal
behaviour" to compare with. `upi/simulate.py` creates 1,500 users over 210 days instead (1.18 million
payments, 0.79% anomalous), each with their own payees, hours, bills and spending level.

Many **legitimate** payments are odd too: travel days, market visits, medical bills, big purchases, moving
house. They are labelled normal, so flagging everything rare does not work.

![Class balance](reports/figures/eda_class_balance.png)

An early version had a shortcut. Normal users never paid a new shop twice within minutes, so one feature
(`payee_age_days`) reached 0.48 PR-AUC alone. Adding ordinary quick repeats, such as a forgotten item or a
second round of tea, cut it to 0.08.

## How it works

1. **44 features** describe each payment against the user's own behaviour: amount vs usual, payee history, pace,
   hour. 23 use only earlier payments, and a test proves it by deleting the future and comparing. The other 21
   read the whole statement: did this payee come up again, was this the start of a burst?
2. **LightGBM** recognises risky patterns. Shown as *Suspicious*, with reasons ranked by SHAP.
3. **Rarity checks** use no labels. They flag payments that are very rare for the user, and unusually large weeks
   of repeated payments to someone new. Shown as *Unusual for you*.

Using later payments is fair here because the app reviews a finished statement. It would not be possible when
blocking payments live; for that, use the "past payments only" row below. In training and testing, no period
sees payments beyond its own last day.

Many bank statements have dates but no times, so a second pair of models covers that case.

The page is plain HTML, CSS and JavaScript in `web/`. `server.py` is a small FastAPI app that serves it and
scores uploads. The **Model numbers** tab shows the results below.

## Results

Trained on days 0–119 plus 2,000 extra simulated users, tuned on days 120–139, thresholds set on 140–159, tested
on 160–209. One user in five is kept out of everything except the test.

| Test period | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| Amount z-score | 0.03 | 0.05 | 0.17 | 0.08 |
| Rules | 0.10 | 0.16 | 0.22 | 0.18 |
| Isolation Forest | 0.16 | 0.25 | 0.22 | 0.23 |
| LightGBM, past payments only | 0.56 | 0.56 | 0.52 | 0.54 |
| **LightGBM, whole statement** | **0.75** (95% CI 0.72–0.78) | **0.65** | **0.70** | **0.68** |
| Same, users never seen before | 0.79 | 0.66 | 0.73 | 0.70 |
| Same, statements without times | 0.59 | 0.58 | 0.54 | 0.56 |
| Same, a different population* | 0.56 | 0.55 | 0.50 | 0.52 |

\* Busier, richer users with later hours, more one-off payees and subtler anomalies.

The whole app, with the rarity checks on:

| Setting | Precision | Recall | F1 | Incidents caught | Alerts per user per month |
|---|---|---|---|---|---|
| Balanced | 0.54 | 0.72 | 0.61 | 64% | 1.4 |
| More alerts | 0.40 | 0.82 | 0.54 | 80% | 2.1 |
| Balanced, no times | 0.47 | 0.57 | 0.52 | 48% | 1.2 |
| More alerts, no times | 0.31 | 0.79 | 0.45 | 78% | 2.6 |

![Precision and recall](reports/figures/eval_pr_curve.png)

### Unfamiliar anomalies

A model trained on labels tends to miss kinds of anomaly it was not shown. Two things reduce that: a third of
the extra training anomalies are random mixes of oddities, and the rarity checks do not depend on labels.

![Unfamiliar anomalies](reports/figures/eval_unfamiliar.png)

On two attack types never used for training, LightGBM alone catches 17% of incidents and the app 45%: 63% of
"Rs 1 test, then a large payment" and 27% of slow drains. The rarity checks were designed with an earlier
simulated set of these attacks, and these numbers are from a fresh set.

## Limits

- **All results are on simulated data.** They compare methods fairly, but do not predict accuracy on real
  statements. That needs real, labelled payments.
- **Slow drains are often missed** (27% of incidents caught): moderately large payments spread over several days.
- **Single large payments are hard.** The Balanced setting catches 27% of large payments to a new payee and 48%
  of unusual amounts, because they look like ordinary big purchases. "More alerts" catches 52% and 76%.
- **Legitimate oddities raise false alarms:** LightGBM flags about 11% of big purchases and 14% of market visits.
- The first 20 payments in a statement are only used to learn habits.
- Google Pay and PhonePe PDF parsing was tested on text written to match their layout, not on real files.

## Privacy

Statements are processed in memory and never saved by the app. The server only accepts connections from your
own computer. If you host it elsewhere, uploads go to that host.
`.gitignore` excludes PDFs and `my_statements/`.
