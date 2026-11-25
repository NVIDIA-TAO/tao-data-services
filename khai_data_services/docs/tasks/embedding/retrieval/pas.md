# Mining NV PAS training pairs with SigLIP2

The metadata-confusion miner from the zero-seed SigLIP2 DEFT experiment is one method name in two modules, chosen together: `gap_analysis.deterministic_v2` finds the gaps (steps 1–3) and `mining.deterministic_v2` selects the training pairs for them (steps 4–5). `knn_embedding` and `hybrid_mining` are unchanged on PAS data. The method name is looked up per task (`ops/tasks/__init__.py`, `DETERMINISTIC_V2`): this package (`native.py`) serves `embedding.retrieval.v1` rows with PAS metadata, and another task adds its own package there.

## Select training pairs

1. Supply the round's scoring checkpoint and the validation and training **Khai JSONL** manifests. The proxy can contain paired rows, or separate query and gallery roles. Both use the original attribute IDs, accessory IDs, captions, source dataset and Easy/Medium/Hard difficulty. Supply previously acquired training sample IDs with `--exclude`.
2. The checkpoint encodes validation captions and crops. Each query searches its source dataset's gallery. Ground truth uses all specified scalar attributes and accessories, unioned across the metadata signatures of each exact caption. AP uses the full ranking. The miner takes the lowest 25% within each dataset and difficulty, omits AP=1 and zero-ground-truth queries, and rotates across strata up to 10,000 queries.
3. The miner examines the top 20 results for each selected query. A negative must score strictly above the weakest relevant image to support a confusion. The target is a known scalar mismatch on an attribute specified by the query. A missing value, a camouflage/hue ambiguity, an absent accessory alone, or incompatible query signatures cannot supply that target.
4. Candidates can come from any source dataset in the training pool. The miner holds the other specified attributes and accessories fixed. On the positive side, both the crop and its own caption carry the expected focal attribute. On the contrast side, both carry the observed focal attribute. Paired metadata conflicts, seed rows and previously acquired pair IDs are excluded. The first supported confusion with any eligible training pairs is used.
5. TMM ranks the eligible **training captions** against the validation caption in the same checkpoint's text embedding space. The GPU route uses the same cuML nearest-neighbor backend as `tmm nearest_neighbors`. The deterministic CPU route supports archived FP32 embeddings. There is no minimum cosine cutoff. Ten slots allocate five positive and five contrast links. Five slots allocate three positive and two contrast links. Empty sides stay empty. Across gaps, the miner admits links one slot at a time under the unique-pair cap. The training manifest keeps each selected crop with its original caption. With Khai JSONL, an explicit integer `idx` breaks ties, otherwise the miner uses the zero-based pool row number, as in the PAS-light adapter.

## Run it in a plan

A plan asks for both methods: `{"gap_analysis": {"name": "deterministic_v2"}, "mining": {"name": "deterministic_v2"}}`. Their params are `gap_fraction` (0.25), `max_gap_queries` (10,000) and `evidence_depth` (20) for the gap analysis, and `neighbors_per_query` (5; at least 2) and `max_samples` (50,000 new pairs) for mining. The zero-seed full NV PAS campaign used five neighbors per query through internal iteration 12, ten from iteration 13, and a 50,000-new-pair round cap.

The gap analysis scores the proxy with the round's checkpoint through that checkpoint's evaluation: the evaluate Job saves each proxy row's unit vector (`embeddings`: a query row's caption vector, a gallery row's image vector), so the task analyzer (`ops/analysis.py`) runs it without a model, with `known_vectors` in place of the encoder (`ops/tasks/__init__.py`). It returns the analyzer's failure report: the gaps grouped by their first supported confusion (`attribute: expected -> observed`, failure kind `attribute.confusion`; gaps without one form a `retrieval.low_ap` group, which nothing is mined for). The whole gap report, with each gap's AP and ranked confusion evidence, is saved as the report's `provenance.report`. The round's `mine` Job reads the gaps from it (`options.gap_report`) and their captions' vectors from the evaluation's proxy embeddings (`options.proxy_embeddings`), so it encodes only the pool captions; without the report, mining scores the proxy itself. With no `max_samples` (the default) every eligible pair is kept; 25 slots (the default) are 13 positive and 12 contrast.

Both read the PAS vocabulary from `options.gap_options.vocab_dir` (the dataset's `vocab/` folder in a plan); without one they use the package's NV PAS v3.1.1 scalar vocabulary. An explicit vocabulary directory can also supply the accessory vocabulary. Search runs on `auto`: cuML on a RAPIDS-enabled GPU, else the CPU; the selection records the device. `selected.jsonl` contains unique, unchanged training rows. In `selection.json`, `deft_links` records each validation-to-training link with its side, similarity, root and numeric pair ID. Multiple links can select the same training row.

The Python API (`mining.mine_round`) also takes an exploration fraction and callback, which the replay comparison uses; the plan methods do not explore.

## Replay a saved DEFT round

The replay reads the archived evaluation, SQLite pool, history and checkpoint-bound caption vectors. It verifies their recorded hashes and writes into a new output directory. Internal mining iteration 1 is the initial baseline proposal, called iteration 0 in the PAS-light report. Later internal iterations mine with the preceding round's selected checkpoint.

```bash
python -m khai_data_services.ops.tasks.embedding.retrieval.pas.replay \
  --run /path/to/deft_run --iteration 1 --output /path/to/new_selection
```

By default the replay uses verified evaluation evidence when present and repairs historical missing-value confusions. Use `--as-recorded` to reproduce an older published round with its original annotations and confusion records. The replay summary records the mode. Live mining always treats missing observations as unknown.

On PAS-light iteration 0 both modes select the same 206 validation gaps. The default reproduces the verified 959 training pairs and 1,423 ordered links with identical FP32 scores. The as-recorded replay reproduces the initial 964 pairs and 1,431 ordered links. Its largest CPU versus original GPU score difference was 0.000000358.

The replay writes a mining proposal with `mined_pairs.jsonl`, all query links, unique new and cumulative IDs, and a summary. The training controller handles round scheduling and the experiment’s cumulative data-usage limit. For installations with RAPIDS and a CUDA device, `--device cuda` enables the shared cuML search. The packless image-vector-only selector lacks the caption vectors and validation evidence for this method.

### Verify a replay

From the repository root, the following compares every selected pair and every ordered link with the verified PAS-light export.

```bash
PAS_DEFT_REFERENCE_DIR=/path/to/deft_ngc_pas_light_iter0_20261117 \
  python -m pytest -s khai_data_services/tests/ops/unit/mining/pas/test_replay.py
```

To compare the original zero-seed NV PAS round 1, use the full run and the directory produced by the default replay.

```bash
PAS_DEFT_LEGACY_REFERENCE_DIR=/path/to/deft_zero_seed_original_pas_20261116 \
PAS_DEFT_LEGACY_OUTPUT_DIR=/path/to/new_selection \
  python -m pytest -s khai_data_services/tests/ops/unit/mining/pas/test_legacy_replay.py
```

The comparator uses the historical links for unaffected queries and the archived selector with corrected unknown-value evidence for affected queries. A historical observed ID of `-1` denotes a missing label. Interpreting it as a negative list index could incorrectly assign the last vocabulary label to the crop.

The complete first round of the zero-seed NV PAS experiment used 1,999,953 input training pairs and 5,245 selected validation gaps. With missing observations treated as unknown, all 18,601 selected training IDs and 20,525 ordered validation-to-training links matched the corrected reference. The largest absolute FP32 similarity difference from the reference was 0.000000536. For the historical comparison, the test reran as-recorded selection on all 23 affected query groups and combined them with the unaffected groups from the complete replay. All 18,572 historical IDs and all 20,483 ordered links matched. The corrected selection adds 30 training IDs and removes one.

## Implementation

The PAS task package contains the native operation adapter (`native.py`), round orchestration (`mining.py`), gap and pair selection (`selection.py`), training pool index (`index.py`), validation scoring (`validation.py`), archive replay (`replay.py`), and the bundled scalar vocabulary (`attribute_vocab.json`). [PAS task package](../../../../ops/tasks/embedding/retrieval/pas/)

Both PAS retrieval and the TAO `tmm nearest_neighbors` command use the shared TMM backend. [Shared backend](../../../../ops/tmm/)

For the model scorer and its configuration, see the [general mining guide](../../../mining.md#prediction-uncertainty).
