# Recorded mining selections

One staged tiny SigLIP2-PAS model, a proxy of 4 rows and a pool of 12, mined three ways
(`knn_embedding`, `hybrid_mining` with and without exploration). Each folder holds:

| file | what | written by |
|---|---|---|
| `proxy.jsonl`, `mining_pool.jsonl` | the dataset rows | the recording |
| `values.json` | the Job's decision values (`{options, scoring}`) | the host's resolution |
| `measurements.json` | the proxy's per-sample measurements | the model stack's `evaluate` |
| `embed-proxy/`, `embed-pool/` | the embeddings (`knn_embedding`) | the model stack's `embed` |
| `score/` | the mining scores (`hybrid_mining`) | the model stack's `score` |
| `request.json` | the policy, the excluded pool ids and the embedding space | the recording |
| `single_job_selection.json` | `selection.json` of the single `khai-op mine` Job that ran the model and the selection in one process, before the stacks exchanged files | that Job |

`tests/ops/unit/mining/test_golden_split.py` runs `analyze` and `mine` on the saved files and
compares with `single_job_selection.json`: the same samples in the same order.
