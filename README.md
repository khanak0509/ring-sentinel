# Ring Sentinel

Detects fraud rings that farm first-transaction referral / cashback payouts on a payments platform.

## The loss

Rings spin up batches of accounts, each does one qualifying transaction, then the cashback is pulled out over UPI. Once that payout leaves, the money is gone. This is not marketing spend.

```mermaid
flowchart LR
    A[synthetic accounts] --> B[one qualifying txn]
    B --> C[cashback claimed]
    C --> D[UPI withdraw]
    D --> E[money left the rail]
```

## Data

Four populations, same fields, split by group so a ring/cluster/hub never straddles train / val / held-out.

```mermaid
flowchart TB
    subgraph pop [four populations]
        I[independent users]
        H[innocent clusters<br/>household / office]
        C[CGNAT hubs<br/>shared ip_subnet only]
        R[planted rings]
    end
    pop --> S[group-level split]
    S --> T[train 60%]
    S --> V[validation 20%]
    S --> O[held-out 20%]
```

**Independent users.** Unique signals. Background noise. They don't form multi-account clusters.

**Innocent clusters.** 2-6 accounts, household or shared office, sharing 1-2 signals. Signups are messy. Activity is mixed.

**CGNAT hubs.** 6-50 accounts sharing only `ip_subnet`. Everything else is independent, like unrelated people on the same Indian mobile NAT block. Graph code treats them like anyone else, so you get one fat connected component from a single signal. That's the trap for a size-and-density model. They get their own eval slice; we don't dump them into the innocent-cluster FPR.

**Rings.** 3-12 accounts, sharing some but not all of the four identity signals. Most sign up in a tight burst. About a quarter stagger over days/weeks. One txn, fast claim, fast withdraw, then quiet.

About 10% of innocent clusters and CGNAT hubs (`FAST_WITHDRAWING_CLUSTER_FRACTION` in `config.py`) copy ring claim/withdraw/dormancy *and* signup timing, whole cluster, not per account. Otherwise the medians never look like rings and the task is too easy. Size and how many signal types they share stay honest.

```mermaid
flowchart LR
    subgraph ring [ring]
        r1((a)) --- r2((b))
        r1 --- r3((c))
        r2 --- r3
    end
    subgraph house [innocent cluster]
        h1((a)) --- h2((b))
    end
    subgraph cgnat [CGNAT hub]
        c1((a)) --- c2((b))
        c2 --- c3((c))
        c3 --- c4((d))
        c1 --- c3
        c1 --- c4
        c2 --- c4
    end
```

Same graph builder for all three. Rings share a subset of signals. Households share 1-2. CGNAT is one IP, lots of unrelated people.

## Architecture

**Identity graph.** Nodes are accounts. Edge if they share a signal. Connected components are the candidates. No special case for any population.

**Cluster features.** Size, density, signal-type count, signup spread, single-txn fraction, median claim-to-withdraw hours, post-withdraw dormancy. Dataclass, not a dict.

**Classifier.** Gradient boosting (LightGBM, or sklearn if LightGBM isn't there). Same trainer, two feature lists: structural only vs full.

No GNN. We have a handful of features on a few hundred clusters. A boosted tree is enough and you can actually audit it.

**Thresholds.** Each model gets its own sweep on validation (0.05 to 0.95). Pick the cut that maxes recovered payout minus review cost, with a daily review cap. Saved in `models/threshold.json`. Eval uses each model's own cut.

**Explanation.** LangChain chain: `prompt | llm.with_structured_output(RingFlagExplanation)`. Features + score in, structured evidence out. If the LLM dies, a rule fallback runs and stderr says which path fired.

No LangGraph. The pipeline is a straight line. No agent loop to manage.

**API.** `POST /evaluate` scores a batch and returns recommendations. It does not freeze anything. Decisions go to `audit_log.jsonl`.

```mermaid
flowchart LR
    A[accounts + signals] --> B[identity graph]
    B --> C[connected components]
    C --> D[cluster features]
    D --> E[full-feature model]
    E --> F[model's own threshold]
    F --> G{LangChain?}
    G -->|ok| H[structured explanation]
    G -->|fail| I[rule fallback]
    H --> J[advisory API + audit log]
    I --> J
```

## Ablation

From `eval_harness/output/ablation_report.csv`:

| model | overall_precision | overall_recall | innocent_cluster_false_positive_rate | cgnat_hub_false_positive_rate | ring_tight_burst_recall | ring_staggered_recall |
|---|---|---|---|---|---|---|
| structural_only | 0.6097560975609756 | 0.9615384615384616 | 0.4838709677419355 | 0.14285714285714285 | 1.0 | 0.875 |
| full_feature | 0.9259259259259259 | 0.9615384615384616 | 0.06451612903225806 | 0.0 | 1.0 | 0.875 |

On all-negative slices we report FPR (precision isn't defined). On all-positive ring subtypes we report recall.

Structural-only: innocent FPR 0.4838709677419355, CGNAT FPR 0.14285714285714285. Full-feature: innocent FPR 0.06451612903225806, CGNAT FPR 0.0. Same overall recall 0.9615384615384616.

```mermaid
flowchart TB
    F[cluster features] --> S[structural only<br/>size density signal types]
    F --> U[full feature<br/>+ signup withdraw dormancy]
    S --> SR[held-out<br/>precision 0.61  recall 0.96<br/>innocent FPR 0.48  CGNAT FPR 0.14]
    U --> UR[held-out<br/>precision 0.93  recall 0.96<br/>innocent FPR 0.06  CGNAT FPR 0.00]
```

## PR curve

![PR Curve](eval_harness/output/pr_curve.png)

## Why recall wins the threshold

`REVIEW_COST_PER_CLUSTER` is 50.0. `AVERAGE_RING_PAYOUT_LOSS` is 5000.0. That's 100:1. Missing a ring costs a hundred reviews. So the sweep picks a low cut: structural_only 0.12 (val recall 1.0, precision 0.6122448979591837), full_feature 0.05 (val recall 0.9666666666666667, precision 0.8787878787878788).

```mermaid
flowchart LR
    M[missed ring] -->|5000| L[real UPI loss]
    F[false positive] -->|50| R[one review]
    L -.->|100 to 1| F
```

## What broke

See `eval_harness/output/missed_clusters.txt`.

Full-feature (threshold 0.0500) missed `comp_00020`, staggered. size 5, density 1.000000, signal_type_count 1, signup_time_spread_hours 237.044444, fraction_with_single_transaction 0.600000, median_hours_from_claim_to_withdrawal 0.716944, fraction_dormant_after_withdrawal 0.600000, risk_score 0.005250.

Structural-only (threshold 0.1200) missed a different one, `comp_00025`, also staggered. size 6, density 1.000000, signal_type_count 1, signup_time_spread_hours 340.606389, fraction_with_single_transaction 0.666667, median_hours_from_claim_to_withdrawal 0.644722, fraction_dormant_after_withdrawal 0.666667, risk_score 0.110650.

Both: one shared signal, signup spread over days, only partial dormancy. Staggered recall is 0.875 for both models. Tight-burst is 1.0. That's the known miss. Not hiding it.

```mermaid
flowchart LR
    subgraph caught [caught]
        TB[tight-burst recall 1.0]
    end
    subgraph miss [missed]
        ST[staggered recall 0.875]
        A[comp_00020 full-feature]
        B[comp_00025 structural-only]
        ST --- A
        ST --- B
    end
```

## API smoke test

`POST /evaluate` on 12 held-out accounts (7 from `ring_0005`, 5 from `innocent_0000`) returned 200. Audit log had per-cluster risk_score, primary_evidence, recommended_action. LangChain did not run. Stderr, twice:

```
explain_cluster path=rule_based fallback: OpenAIError: Missing credentials. Please pass an `api_key`, `workload_identity`, `admin_api_key`, or set the `OPENAI_API_KEY` or `OPENAI_ADMIN_KEY` environment variable.
```

```mermaid
sequenceDiagram
    participant C as client
    participant A as POST /evaluate
    participant M as full-feature model
    participant E as explainer
    participant L as audit_log.jsonl
    C->>A: 12 held-out accounts
    A->>M: cluster features
    M-->>A: risk scores
    A->>E: explain_cluster
    E-->>A: rule_based fallback
    A->>L: per-cluster evidence
    A-->>C: 200 advisory result
```

## Repro

```bash
bash run_all.sh
```

Seed 42 (`config.DEFAULT_SEED`). That rebuilds data, models, thresholds, `ablation_report.csv`, and `pr_curve.png`. Numbers here are from those files plus `python3 -m eval_harness.investigate_misses`.

```bash
pip install -r requirements.txt
bash run_all.sh
python3 -m pytest tests/ -v
python3 -m eval_harness.investigate_misses
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

## Thanks:) 