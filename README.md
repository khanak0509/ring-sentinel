# Ring Sentinel

Detects fraud rings that farm first-transaction referral / cashback payouts on a payments platform.

- Links accounts that share identity signals, then scores each linked cluster.
- Beats every baseline on net value in 10 out of 10 seeds, including a tuned one-line rule and "flag everything".
- Still catches 72-77% of rings using a timing or activity trick it never saw in training. The behavioral model alone catches 0-11%.
- Serves advisory results through an API with evidence for each flag.

All data is synthetic. See [Limits](#limits).

## The loss

Rings spin up batches of accounts, each does one qualifying transaction, then the cashback is pulled out over UPI. Once that payout leaves, the money is gone. This is not marketing spend.

![How a ring turns synthetic accounts into a UPI withdrawal](docs/diagrams/payout-flow.png)

## Results

Means over 10 seeds. Each seed regenerates the data, retrains, picks thresholds on validation and scores a held-out set of about 190 clusters, roughly 60 of them rings.

| detector | net value (₹) | recall | precision | false positives |
|---|---|---|---|---|
| withdraw under 1h (one-line rule) | 104k | 0.59 | 0.56 | 28.0 |
| flag everything | 119k | 1.00 | 0.31 | 133.7 |
| best single feature, tuned | 170k | 0.98 | 0.46 | 67.3 |
| logistic regression | 178k | 0.94 | 0.60 | 36.6 |
| structural-only model | 178k | 0.78 | 0.84 | 10.4 |
| full-feature model | 203k | 0.96 | 0.89 | 7.3 |
| **combined (what the API serves)** | **198k** | **0.96** | **0.79** | **15.9** |

![Held-out net value for each detector across 10 seeds](eval_harness/output/net_value.png)

### Why serve combined when full-feature scores higher?

Because fraudsters change tactics. I hid one tactic at a time from training and validation, then measured recall on held-out rings that use it:

| hidden tactic | full-feature | structural-only | combined |
|---|---|---|---|
| patient (waits days to withdraw) | 0.00 | 0.77 | 0.77 |
| active (keeps transacting) | 0.11 | 0.72 | 0.72 |
| bridged (real users mixed in) | 0.84 | 0.77 | 0.90 |

The full-feature model learns timing and activity, which a ring can change for free. Sharing devices and bank accounts is harder to avoid. Flagging when either model fires costs about 3% of net value on known tactics and keeps most of the recall on new ones.

### Precision and recall

![Precision-recall curves on the held-out set](eval_harness/output/pr_curve.png)

## Data

Four populations, same fields, split by group so a ring/cluster/hub never straddles train / val / held-out.

![Four populations split by group into train, validation and held-out](docs/diagrams/data-split.png)

**Independent users.** Unique signals. Background noise. They don't form clusters.

**Innocent clusters.** 2-6 accounts, household or shared office, sharing 1-2 signals. About a third join within days of each other. 20% copy ring timing completely: burst signup, fast claim, fast withdraw, then quiet.

**CGNAT hubs.** 6-50 unrelated accounts sharing only `ip_subnet`, like people on the same Indian mobile NAT block. They form one fat component from a single signal, which is a trap for a size-and-density model. 20% copy ring timing.

**Rings.** 3-12 accounts sharing one to three of the four signals. A quarter stagger signups over three weeks. Each ring can also use any mix of these:

| tactic | share of rings | what it does |
|---|---|---|
| patient | 35% | claims and withdraws at the pace of a normal household |
| active | 30% | keeps transacting so accounts don't look dormant |
| bridged | 20% | one or two real users share a signal with the ring |

<img src="docs/diagrams/population-graphs.png" alt="Identity graphs for a ring, an innocent cluster and a CGNAT hub" width="420">

All the rates are in `config.py`.

## Architecture

<img src="docs/diagrams/pipeline.png" alt="Pipeline from accounts to advisory API and audit log" width="420">

**Identity graph.** Nodes are accounts. Edge if they share a signal. Connected components are the candidates. No special case for any population.

**Cluster features.** 4 structural (size, density, signal types, multi-signal edges) and 9 behavioral (signup spread, claim and withdrawal timing, activity, dormancy). Some use the interquartile range, so one real user bridged into a ring doesn't hide it.

**Models.** Two small LightGBM models, structural-only and full-feature. No GNN: there are 13 features and a few hundred clusters, and a boosted tree is easier to audit.

**Thresholds.** Each model gets its own cut, picked on validation to maximize net value under a daily review cap.

**Explanation.** LangChain chain: `prompt | llm.with_structured_output(RingFlagExplanation)`. Only flagged clusters go to the LLM, and it only writes the evidence. Cluster id, score and action are set in code. If the LLM fails, a rule-based explanation is used.

**Actions.** Not flagged: `monitor`. Flagged: `manual_review`, or `auto_hold` when the full-feature score is 0.85 or higher. The API only recommends. It does not freeze anything.

## Net value

```
flagging a cluster = 500 x ring accounts - 100 x real accounts - 50 per review
```

These rupee amounts are assumptions, not measured numbers. The ranking of combined over every baseline holds when the cost of bothering a real user goes from 0 to 200:

| cost per real account (₹) | 0 | 50 | 100 | 200 |
|---|---|---|---|---|
| flag everything | 211k | 165k | 119k | 27k |
| best single feature | 210k | 190k | 170k | 129k |
| logistic regression | 205k | 192k | 178k | 150k |
| combined | 212k | 205k | 198k | 183k |

At zero cost, flagging everything is nearly as good. The model earns its place when false positives hurt.

## Limits

- **Synthetic data.** I wrote the generator, so these numbers show the method works on the patterns I planted. They don't predict performance on real traffic.
- **CGNAT hubs.** Combined flags 26% of them, against 12% for full-feature. That is the main cost of the safety net.
- **Staggered rings** are the weakest known slice, at 0.86 recall.
- **Prevalence.** Rings are about 30% of clusters here. In production they would be much rarer, so precision would be lower.
- **LLM wording** is limited by the prompt, not checked by code. Score and action can't be changed by the LLM, but a reviewer should treat the evidence text as a summary.
- **Thresholds** come from one validation split per seed and would need regular re-tuning.

## API example

`POST /evaluate` on 7 held-out accounts, shortened:

| cluster | flagged by | score | action |
|---|---|---|---|
| ring, patient and active | both models | 0.98 | `auto_hold` |
| household with ring-like timing | neither | 0.02 | `monitor` |

The household withdrew in 0.38 hours, so the one-line rule would have flagged it and missed the ring.

![Sequence of a POST /evaluate request](docs/diagrams/api-sequence.png)

Each response includes `flagged_by` and `primary_evidence`. Decisions are appended to `audit_log.jsonl`.

Evidence written by `gpt-4o-mini` for that ring, from a real run:

```
Cluster size is 3 accounts.
Edge density is 1.000, indicating a fully connected network among accounts.
All accounts share the same dominant signal type: device_fingerprint.
All accounts have a multi signal edge fraction of 1.00, indicating complete overlap in signal types.
All accounts have claimed cashback, with a fraction of 1.00.
```

## Run it

```bash
pip install -r requirements.txt
bash run_all.sh
python3 -m pytest
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

`run_all.sh` takes under a minute on a laptop. It rebuilds the data, models and thresholds for seed 42, then runs the 10-seed evaluation (seeds 1-10). Design choices were made on seeds 101-104, not on the reported ones.

LLM explanations are optional. Put `OPENAI_API_KEY=...` in a `.env` file (ignored by git) and add `--env-file .env` to the `uvicorn` command. Without a key, the API uses the rule-based explanations.

Everything in this README comes from `eval_harness/output/`:

| file | contents |
|---|---|
| `multi_seed_summary.csv`, `multi_seed_results.csv` | results per detector, mean and per seed |
| `unseen_tactics.csv` | recall on tactics hidden from training |
| `cost_sensitivity.csv` | net value at different costs |
| `ablation_report.csv`, `missed_clusters.txt` | seed 42: the saved models and the rings each one missed |

Diagram sources are the `.mmd` files in `docs/diagrams/`. To re-render one:

```bash
npx -p @mermaid-js/mermaid-cli mmdc -i docs/diagrams/pipeline.mmd -o docs/diagrams/pipeline.png --size 1600 -b white
```

## Thanks:)
