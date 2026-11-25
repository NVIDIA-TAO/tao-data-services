# Image mining with SigLIP2

Generic image mining retrieves neighbors of failure seeds and can reserve part of the budget for uncertainty-based exploration. In a DEFT round the seeds are the proxy samples the route step sent to mining (the mine request's `routing`) and their vectors are the analyzed evaluation's (`embeddings`), so only the pool is encoded; without them the native `mine` flow analyzes the proxy itself and seeds from its failing samples. `max_samples` null (the default) means no limit; hybrid exploration needs a limit. For NV PAS data, the `deterministic_v2` gap analysis and mining use the task's metadata and caption retrieval rules. [NV PAS mining and DEFT replay](tasks/embedding/retrieval/pas.md)

## Ownership and layout

```text
khai/core/cv/
  schema/mining.py                    # identities, exclusions, evidence, versioned request/result
  schema/methods/mining.py            # KNN/hybrid params and uncertainty weights
  config/models/siglip2/mining.py     # prompt groups/bank; PAS inherits these
  defaults.py                        # composition-root method defaults

khai_data_services/ops/methods/mining/
  base.py                            # MiningMethod and local embedding buffers
  knn_embedding.py                    # legacy KNN strategy and chunked cosine search
  uncertainty.py                     # uncertainty signals and exploration ranking
  hybrid.py                          # generic retrieval and pool-wide uncertainty selection
  utils.py                           # embedding math and identity/exclusion screening

SigLIP2 model pack
  scripts/mining.py                   # staged-image composition and model encoder
  scripts/enhance.py                  # native mine operation dispatch
  utils/mining_scoring.py             # image/text prompt scoring
```

Public data and configuration definitions live in khai. `MiningSample`,
`MiningBatch`, `PredictionGroup` and `PredictionFeatures` remain worker-local
containers for NumPy buffers; they are not serialized contracts. Search cursors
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
3. Reserve `ceil(max_samples * exploration_fraction)` slots for exploration.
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
prompt-bank inference or view scoring on the image-only path. Positive exploration requires evidence for every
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

## Native `khai-op mine`

Install tao-core from the `tao-core` submodule and this repo's ops extra:

```bash
uv pip install -e "../tao-core/khai[op]" -e ".[ops]"
```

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

Add `mining.prompts` to the existing staged model configuration JSON:

```json
{
  "mining": {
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
khai-op mine --model siglip2 --checkpoint /staged/siglip2.ckpt \
  --config config.json --values values.json \
  --data proxy.jsonl --images /staged/proxy \
  --pool pool.jsonl --pool-images /staged/pool --output out/
```

The native operation evaluates the annotated proxy and uses its gap analyzer to
choose failure seeds. The pool contains image rows. Optional `acquisition_unit_id`,
`content_sha256`, and ordered `mining_views` filenames carry screening/view inputs;
images and views must stay within the supplied image root. `--exclude` supplies a
JSON list of previously acquired sample IDs. Unit/hash exclusion sets are available
through `ImageMiningRequest` in the Python API.

For generic image-only hybrid mining, `--top-k` overrides `neighbors_per_query`,
`--similarity-threshold` overrides `min_similarity`, and `--max-samples` overrides
the total budget. Other params come from the resolved values file. Hybrid image
mining rejects `--embedding-space`; use prepared buffers for cached embeddings.

Outputs include `gap_report.json`, `selected.jsonl`, `selection.json` and
`result.json`. The selection file retains native operation metadata plus the
versioned mining result's matches, summary and evidence. This is workflow
completion evidence, not evidence of final model quality.

## Python composition and integration limits

Use `SigLIP2MiningEncoder(pack, checkpoint)`, optional
`PasPromptScorer(encoder, SigLIP2PromptBank.parse(prompt_dict))`, and
`SigLIP2Miner(encoder, scorer).mine(request, policy)` for staged images.
`request` is core's `ImageMiningRequest`; `policy` is `HybridMiningParams`.
Use `scorer=None` for retrieval-only mining. A separate frozen retrieval encoder
can keep geometry stable while the prediction model changes.

For cached arrays or future task adapters, call
`HybridMining(resolved_params).select(MiningBatch(...))`. Supply core
`PredictionEvidence` per eligible candidate when exploration is enabled. The
registered `run` interface accepts `{"batch": prepared_batch}`. The optional
cancellation callback is propagated through encoding, scoring and selection;
a running kernel or single file read is not preempted.

The generic artifact-backed `AnnotatedNeighborSelector` still accepts legacy KNN
query/pool inputs; hybrid is not enabled by changing that selector's method name.
A host runs hybrid as a `mine.<model>` Job (`jobs/operations.MineOp`): it
returns a `Selection` of pool rows. A failing text query (a `text` row or a
`role: query` row's `caption`) seeds it as text; text-to-image cosines are far
lower than image-to-image, so text seeds need a lower `min_similarity`.
Existing `SelectRequest`/`Selection` own artifact transport and publication.
The new image request describes already staged worker-local paths.

Core mining contracts and configuration live in tao-core's `khai` package
(`$(TAO_CORE)/khai`, default `../tao-core/khai`).

Inference is batched, but the embedding pool stays in RAM. Exact search costs
approximately `O(Q*N*D)`; novelty updates add `O(B*N*D)` for B selections. Sharded
stores, ANN, distributed mining, detection/segmentation adapters, host iteration
and durable acquisition history remain outside this change. CPU tests use
synthetic selection cases and tiny fixed/NaFlex models; GPU execution, production
checkpoint quality and acquisition gains require separate validation.
