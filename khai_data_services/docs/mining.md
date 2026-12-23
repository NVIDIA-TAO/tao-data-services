# Mining with SigLIP2 and PAS

Mining combines two acquisition strategies: retrieve neighbors of known failures,
and explore uncertainty across the eligible pool. It returns samples for review
or training; uncertainty does not establish that a sample is a model failure.
`max_samples` null means no limit; hybrid exploration still needs a limit.

## Ownership and layout

```text
khai/core/cv/
  schema/mining.py                    # identities, exclusions, evidence, versioned request/result/scores
  schema/methods/mining.py            # KNN/hybrid params and uncertainty weights
  config/models/siglip2/scoring.py     # prompt groups/bank; PAS inherits these
  defaults.py                        # composition-root method defaults

khai/op/
  mining.py                          # MiningBatch, the mining-scores reader/writer, eligibility screening
  embeddings.py                      # the embeddings reader/writer

khai_data_services/ops/
  methods/mining/base.py             # MiningMethod and the KNN dispatch
  methods/mining/knn_embedding.py    # legacy KNN strategy and chunked cosine search
  methods/mining/uncertainty.py      # exploration ranking
  methods/mining/hybrid.py           # shared-budget retrieval/exploration strategy
  methods/mining/utils.py            # embedding math
  select.py                          # the model-free select step (reads the mining scores)
  flows.py                           # analyze, mine and pseudo_label on saved files

khai_pytorch/ops/models/siglip2/
  scripts/mining.py                   # staged-image composition and model encoder: the scores
  scripts/embed.py                    # the pack's embedder and its score hook
  utils/mining_scoring.py             # image/text prompt scoring
  utils/uncertainty.py                # uncertainty signals
```

Public data and configuration definitions live in khai. Hybrid mining is two
steps that exchange a file, not imports: the model stack's `score` writes the
mining scores and this stack's `select` reads them. The file form is
`MiningScores` (`mining-scores.v1`, in `khai/core/cv/schema/mining.py`): one
JSON document with the embedding space, the evidence identities, the exclusions
and, per scored pool sample and per failure query, its identity and optional
`PredictionEvidence`; beside it two float32 `.npy` matrices (one row per sample,
in document order) that the document names by content digest. `uncertainty`
stays a float64 JSON number and the embeddings keep their float32 bits, so a
selection from the files equals one from the in-memory `MiningBatch`
(`khai.op.mining.write_scores` / `read_scores`). `PredictionGroup` and
`PredictionFeatures` remain the scorer's worker-local containers. Search cursors
and selected-neighbor state also stay beside their algorithms. Core imports no
NumPy, Torch or khai.op. Generic numerical mining imports no model frameworks.

`knn_embedding` remains the default method for existing callers. `hybrid_mining`
is an opt-in registered method with validated core params. Both derive from
`MiningMethod`; hybrid composes cosine retrieval and uncertainty ranking under
one budget. There is no second registry or PAS-specific copy of these strategies.

## Selection behavior

1. Validate identities and screen explicit held-out/history exclusions before
   encoding. Exclusions can name sample IDs, acquisition units or content hashes.
   A declared unit/hash exclusion requires that metadata on every screened row.
   Overlapping query/pool sample IDs are rejected; matching query units/hashes
   are excluded from the pool.
2. Normalize retrieval vectors, enforcing one space and dimension. Score exact
   cosine neighbors in chunks, keeping a bounded candidate list per query.
3. With a `max_samples`, reserve `ceil(max_samples * exploration_fraction)` slots for exploration.
   Retrieve round-robin across failure queries, relaxing `min_similarity` in
   `similarity_step` increments down to `hard_min_similarity` when needed.
   Per-query limits, candidate depth and duplicate screening can underfill the budget.
4. Explore the remaining pool with score
   `(1 - diversity_weight) * uncertainty + diversity_weight * novelty`.
   Novelty is `(1 - maximum cosine similarity) / 2` against failure queries and
   already selected samples. Unused retrieval slots are available to exploration.
5. Apply one global duplicate/source filter and budget. Stable sample IDs break
   ties. Retain selection reasons, scoring identities, effective policy, rejected
   counts and candidate-truncation information in the result.

When `exploration_fraction` is zero, mining needs no prompt bank and performs no
text inference or view scoring. Positive exploration requires evidence for every
eligible candidate. It also works without failure seeds through the Python API.

## Prediction uncertainty

The scorer computes SigLIP pair logits using the checkpoint's learned scale and
bias. Equivalent prompts are collapsed by maximum logit per concept. Each group
explicitly declares `exclusive` or `independent` semantics:

- Exclusive concepts use softmax, normalized entropy and top-two margin ambiguity.
- Independent attributes use sigmoid and binary entropy/ambiguity; the most
  ambiguous attribute supplies each signal.
- Supplied, named image views can add normalized Jensen–Shannon disagreement.
  A positive disagreement weight requires at least two measured views.

The explicit entropy/margin/disagreement weights sum to one. The largest group
uncertainty is retained for each sample. Model and scoring-context identities bind
checkpoint/LoRA settings, preprocessing, prompts, semantics, weights and views.
Retrieval and prediction encoders may differ; embeddings are reused only when
both declare the same space. Keep their configuration fixed during mining.

These are acquisition priorities, not calibrated probabilities of error.
Confidently wrong predictions and missing concepts can remain undiscovered.
Review acquired samples and evaluate improvements on a separate validation set.

## Mining is two stacks and the files between them

No Job runs a model and a selection in one process. What only a model can do runs in the model's
container and saves a file; this stack selects from the files and loads no model:

| step | stack | reads | writes |
|---|---|---|---|
| `predict` (or `evaluate`) | model | the proxy | `measurements.json` |
| `analyze` | data | the proxy snapshot, the measurements | the gap report (the failing proxy samples are the queries) |
| `embed` (neighbour mining) | model | the proxy, the pool | `embeddings.npy`, `sample_ids.json`, `embeddings.json` each (`khai/embeddings@1`, `khai.op.embeddings`) |
| `score` (hybrid mining) | model | the proxy, the failing sample ids, the pool | `mining_scores.json` and its two matrices (`khai.op.mining`) |
| `mine` | data | the gap report, the pool snapshot and the embeddings or the scores | the selection record and the chosen pool rows |

`mine` (`khai_data_services.ops.flows`) dispatches on the Job's mining method: `hybrid_mining` reads
`options.scores` (it is the `select` operation, `khai_data_services.ops.select`); every other method reads
`options.report`, `options.embeddings` (`{space, queries, pool}`, each `{vectors, sample_ids}` references)
and needs `top_k`, `max_samples` and `similarity_threshold` in `options.policy`. `options.exclude` lists
pool sample ids to skip. The embeddings matrix holds the model's float32 values unchanged and the reader
normalizes them in float64, so the selection equals the one made from the model's vectors in memory
(`tests/ops/unit/mining/test_golden_split.py` holds recorded selections of the single Job this replaced).

### A dataset's own embeddings

A prepared dataset keeps its vectors in the same `khai/embeddings@1` form at its root, beside
`annotations.jsonl`: `embeddings.npy` (float32, one row per sample), `sample_ids.json` (the rows' sample
ids, in row order) and `embeddings.json` (`khai.embeddings.v1`: `space`, `model`, `checkpoint_sha256`,
`dim`, `count`, `normalized`). The manifest then holds ids and labels only. `snapshot` binds the three files
(all or none), `profile` counts them from the metadata, and `check_embeddings` refuses a matrix whose
shape, dtype or normalization disagrees with the metadata, ids the manifest lacks, a sample with both a
columnar and a per-row vector, or another space. The per-row forms (an inline `embedding` list, or
`{"embedding": {"path": ...}}`) still read. `python -m khai.op.datasets to-columnar DIR --format NAME
[--model ID] [--checkpoint-sha256 HEX]` moves a dataset's inline vectors into the columnar form; the
output of an `embed` Job can be copied in as is.

## The model side by hand

Install tao-khai from the `tao-core` submodule and the model stack's ops extra in the model's environment.

Resolve the desired method on the composition side. For example, create
`mining-values.yaml` (these are example overrides, not quality recommendations):

```yaml
methods:
  mining:
    default: hybrid_mining
    hybrid_mining:
      max_samples: 100
      exploration_fraction: 0.3
```

```bash
python -m khai.core.cv values --overrides mining-values.yaml > values.json
```

Add `scoring.prompts` to the existing staged model configuration JSON:

```json
{
  "scoring": {
    "prompts": {
      "groups": [{
        "name": "sleeve_length",
        "concepts": {
          "short": ["a person wearing a short-sleeved shirt"],
          "long": ["a person wearing a long-sleeved shirt"]
        },
        "semantics": "exclusive"
      }],
      "uncertainty": {
        "temperature": 1.0,
        "entropy_weight": 0.5,
        "margin_weight": 0.5,
        "disagreement_weight": 0.0
      },
      "view_names": []
    }
  }
}
```

The ontology and weights are caller choices. Neither core nor the worker ships
a task-specific prompt bank. Both `siglip2` and `siglip2-pas` accept this section;
normal inference/training stays independent of it, with `prompts: null` by default.

```bash
khai-op score --model siglip2-pas --checkpoint /staged/pas.ckpt \
  --config config.json --values values.json \
  --data proxy.jsonl --images /staged/proxy --queries failing.json \
  --pool pool.jsonl --pool-images /staged/pool --output scores/
```

`--queries` is a JSON list of the failing proxy sample ids (the failure seeds: the bad samples of the
gap report `analyze` wrote). The pool contains image rows. Optional `acquisition_unit_id`,
`content_sha256`, and ordered `mining_views` filenames carry screening/view inputs;
images and views must stay within the supplied image root. `--exclude` supplies a
JSON list of previously acquired sample IDs. Unit/hash exclusion sets are available
through `ImageMiningRequest` in the Python API.

`--top-k` overrides `neighbors_per_query`, `--similarity-threshold` overrides `min_similarity`, and
`--max-samples` overrides the total budget. Other params come from the resolved values file.

`score` writes `mining_scores.json`, `candidate_embeddings.npy` and `query_embeddings.npy`; the SigLIP2
packs declare the operation. `select` is a model-free operation of this stack: a `select` (or `mine`)
Job's options name the three score files and the pool snapshot, carry the resolved `hybrid_mining`
method, and it answers the chosen pool rows as a training manifest and the selection record (the
versioned mining result's matches, summary and evidence). It needs no pack, no checkpoint and no GPU.
This is workflow completion evidence, not evidence of final model quality.

## Python composition and integration limits

Use `SigLIP2MiningEncoder(pack, checkpoint)`, optional
`PasPromptScorer(encoder, SigLIP2PromptBank.parse(prompt_dict))`, and
`SigLIP2Miner(encoder, scorer).score(ScoringRequest(request, policy))` for staged
images: it returns the `MiningBatch` that `write_scores` stores.
`request` is core's `ImageMiningRequest`; `policy` is `HybridMiningParams`.
Use `scorer=None` for retrieval-only mining. A separate frozen retrieval encoder
can keep geometry stable while the prediction model changes.

For cached arrays or future task adapters, call
`HybridMining(resolved_params).select(MiningBatch(...))`, with a batch built in
memory or read with `read_scores`. Supply core
`PredictionEvidence` per eligible candidate when exploration is enabled. The
registered `run` interface accepts `{"batch": prepared_batch}`. The optional
cancellation callback is propagated through encoding, scoring and selection;
a running kernel or single file read is not preempted.

The generic artifact-backed `AnnotatedNeighborSelector` still accepts legacy KNN
query/pool inputs; hybrid is not enabled by changing that selector's method name.
A host runs hybrid as a `score` Job in the model's image and a `select` (or `mine`) Job in
the data image, which returns a `Selection` of pool rows. In a step graph the data gear's `mine`
layout (`gear/decisions/layouts.py`) lays that out as four Jobs: `data.mine.seeds` (a decide Job:
the failing proxy sample ids of the gap report and the pool ids mined before), the bound model's
`score.<model>`, the component `select.annotated.mining-scores` (`ops/select.py` `ScoredSelector`,
which refuses scores computed for another report or without those exclusions) and
`select.accumulated`. A failing text query (a `text` row or a
`role: query` row's `caption`) seeds it as text; text-to-image cosines are far
lower than image-to-image, so text seeds need a lower `min_similarity`.
Existing `SelectRequest`/`Selection` own artifact transport and publication.
The new image request describes already staged worker-local paths.

Core mining contracts and configuration live in tao-khai's `khai` package
(`$(TAO_KHAI)/khai`, default `../tao-khai/khai`).

Inference is batched, but the embedding pool stays in RAM. Exact search costs
approximately `O(Q*N*D)`; novelty updates add `O(B*N*D)` for B selections. Sharded
stores, ANN, distributed mining, detection/segmentation adapters, host iteration
and durable acquisition history remain outside this change. CPU tests use
synthetic selection cases and tiny fixed/NaFlex models; GPU execution, production
checkpoint quality and acquisition gains require separate validation.
