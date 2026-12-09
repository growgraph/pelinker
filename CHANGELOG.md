# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `run/eval/run_baselines.py`: the linker system adds two R2 rows on the same span
  decisions, `pelinker.dir_cluster` (the cluster's majority direction) and
  `pelinker.dir_forward` (always `forward`), to ablate the per-mention direction.
- Every report that reads a KB records its sha256 beside its path (`kb_sha256`, from
  `pelinker.kb.registry.kb_provenance`); a fit's catalog records it as
  `provenance.kb_in.sha256`, and the revision curve and controls as `class_kb_sha256`.
- `run/eval/draw_pool.py`: the candidate pair pool (persistent PELinker merges, clustering
  baselines, KB label merge, shared lemma, annotator confusion, random), limited to the
  relations the fit trains on (`--min-mentions-per-entity`, default 20), and the split
  candidates, written for `revision_sheet.py export`.
- `pelinker/eval/composition.py`: the dominant map of a catalog read in canonical space
  from the complete `entity_membership` (`dominant_components`, `dominant_margin`,
  `canonical_projection`), and the gold-composed catalog (`gold_assignments`, `rho_gold`).
- `run_baselines.py` regimes `r1` (partition: abstain-as-singleton and covered-only
  columns, `p_incl` weights via `--sample-manifest`), `r2` (linking: strict and T̂-space
  accuracy, direction, dominant-margin strata, `--margin-cut`) and `e2e`, over several
  `--reference`s and slices `all` / `modelled` / `min<N>`; one JSON + CSV per regime.
- Tier-2 reference readers `load_adjudicated_merges` and `load_senses`
  (`itext,a,b,entity_id,sense,note`), passed as `--adjudication` / `--senses`.
- `persistent_proposals` and `sample_exemplars` in `pelinker.clustering.revision`: how many
  stability draws each merge and split recurs in (matched clusters), and score-stratified
  exemplar mentions per entity and cluster; `reference_matchings` in `stability`.
- `run/eval/revision_sheet.py`: source-blind adjudication of merge pairs and split
  candidates with typed verdicts, a two-stage split flow (glosses, then senses of the gold
  mentions), a blank κ copy for a second adjudicator, and import to tier-2 equivalences
  and a sense file (`load_adjudicated_merges`, `load_senses` in `pelinker.eval.reference`).
  `--split-labels` rows are read under the `relation` / `relation_direction` they carry.
- `run/analysis/revision_persistence.py`: merge and split proposals that recur in at
  least `--min-draws` bootstrap draws, at each `min_cluster_size` of per-draw revision curves.
- `run/analysis/revision_controls.py`: polarity violations and KB-implied (tier-1) merges
  for a `kb_out.json` and, optionally, every size of a revision-curve grid.
- LLM provider `openai-compatible` in `pelinker.eval.llm`: any OpenAI Chat Completions
  host, at `base_url` or `OPENAI_COMPATIBLE_BASE_URL`, key `OPENAI_COMPATIBLE_API_KEY`;
  the base URL is part of its cache key. Other providers' cache keys are unchanged.
- `pelinker.eval.llm_linker.KbLlmLinker` and `run/eval/link_llm.py`: an LLM picks a
  canonical KB id and a direction for every gold span of a document in one request, or
  abstains; invalid answers abstain by cause. `--dry-run` sizes the run without a call.
- `run/eval/run_baselines.py --systems llm` is now the document-level LLM linker (with
  `--llm-base-url`), scored in R1 and R2 with direction; the per-span `LlmLinkerBaseline`
  is removed.
- `data/curated/polarity.review.csv` and `run/preprocessing/derive_polarity_pairs.py`:
  opposite-polarity relation pairs (raise × lower families plus explicit pairs) for the
  polarity checks, derived only from reviewed rows into `data/derived/polarity_pairs.csv`.
- `--grid-jobs N` on `pelinker-model-selection`, `pelinker-dim-selection`,
  `pelinker-scale-curve` and `run/analysis/revision_curve.py` (`grid_n_jobs` in
  `ClusteringOptimizationConfig`): runs the `min_cluster_size` grid's HDBSCAN fits in `N`
  worker processes (`-1`: every core). Default 1. Clusters, DBCV, ARI and the chosen MCS
  are the same for every `N`; `icm` can differ in the last bits.
- Baselines `weak_clf`, `kmeans`, `agglomerative` (linker's PCA / clustering space) and
  `kb_label_merge` in `pelinker.eval.baselines` and `run_baselines.py`, each with a uniform
  `MentionGrouping`; a partition regime (`evaluate_partition`, `--regimes`, `--reference`)
  for every system, and `embed_spans` for span vectors from the linker's windows.
- `skip_umap` (`TransformConfig`, `pelinker-fit skip_umap=`, `--skip-umap` on
  `pelinker-dim-selection`, `pelinker-model-selection`, `pelinker-scale-curve`): HDBSCAN
  clusters the PCA output directly; outputs record `skip_umap: true` and `umap_dim: 0`.
- `pelinker/kb/pair_pool.py`: pools candidate relation pairs from several sources (pairs,
  groupings or per-mention assignments), assigns seeded dev/report halves, and exports a
  source-blind adjudication sheet with a separate key.
- `parent_entity_id` (direct `rdfs:subPropertyOf` parents, `|`-joined) in the RO
  extraction; `extract_properties_ro.py` takes `--owl-path` / `--output-path`, and keeps
  declared inverses again under pandas' string dtype.
- `data/derived/properties.synthesis.2.parents.csv` (`run/preprocessing/derive_parents.py`):
  the KB's parents, plus RO ancestors outside the KB, in a side table; the pairs KB is
  unchanged. `pelinker.kb.parents` reads it (`load_parents`, `ancestors`, `in_subsumption`).
- `run/analysis/revision_curve.py`: HDBSCAN over a `min_cluster_size` grid on one fixed
  embedding, with merges, splits, direction mixing and polarity violations per size
  (`pelinker/clustering/revision.py`) and the cluster labels at every size.
- `pelinker.__version__`. The server reports it as the OpenAPI version, and `/info` adds
  `package_version` and `artifact` (path, `sha256`, `size_bytes` of the loaded `.gz`).
- Linker artifacts carry a format version (`LINKER_FORMAT_VERSION`, `Linker.format_version`,
  `/info` `artifact.format_version`). `Linker.load` reads only `LINKER_FORMAT_VERSION`
  and refuses any other with `UnsupportedLinkerFormatError`.
- `run/loop.embed.kb.corpus.sh --encoder-batch-size N` (default 100).
- Weak labels get three sense rules, declared in curated data and carried by the pairs KB.
  `data/curated/epistemic.csv` (`is_epistemic`) drops a mention of a verb that also means
  "find out" when it reads that way (passive, clausal complement, first-person subject,
  purpose infinitive), today `determines`. `data/curated/idiom_prep.csv` (`idiom_prep`)
  drops a mention whose verb takes a preposition that makes it an idiom, today `controls`
  with "for" ("controlling for age"). `data/curated/read_as.csv`
  (`read_as_entity_id`) records a relation under another (`surface_rule=read_as`), today
  `associated with` under `correlated with`. The KB flags reach the matcher as one
  `VerbFlags` (`VerbFlags.from_kb`), which replaces the positional label sets of
  `MentionDetector`, `split_predicate_labels` and `extract_and_embed_mentions`.
  `DETECTOR_VERSION` is 4. Re-embed to pick it up.

- A scoring-only reference inventory (`pelinker/eval/reference.py`). `fold_map` folds
  each KB id onto its class representative: converse members onto their canonical member
  (tier 0), then along the KB-implied identities of an equivalences file (tier 1,
  `load_equivalences`). The file is validated against the KB: unknown tiers, self-maps,
  ids with two targets, unknown ids and cycles are refused. Training never reads it.
- `data/curated/equivalences.csv`: the KB-implied identities, i.e. converses minted for
  verbs the KB later marks symmetric.
- Span-forced linking (`pelinker/linker/span_linking.py::link_spans`): the linker's
  decision on given spans, read from the W1–W3 window each span covers (`exact`, else the
  best `overlap`), with every gate's verdict kept (`RowDecision`). A failed gate is an
  abstention. `Linker.encode_windows` returns every window unfiltered;
  `Linker.decide_rows` returns the screener, OOV, cluster, membership, KB-out id and
  direction of every row without a threshold.
- Named references (`load_reference`, `Reference`): `kb` applies tier 0 only (the KB as
  the truth); `adj_syn` adds tier 1, adjudicated `synonym` folds and sense splits;
  `adj_syn_sub` also folds `subsumption`. `Reference.class_of` reverses the direction of a
  folded converse member and reads any symmetric relation as `symmetric`.
- Partition metrics (`pelinker/eval/partition.py`): `bcubed` and `partition_scores`
  (B-cubed, homogeneity, completeness, V-measure, AMI, ARI, coverage), with per-span
  weights (`inclusion_weights` = `1 / p_incl`) and abstentions scored as singletons by
  default. `gold_classes` gives each gold span its class under a reference, at
  `relation` or `relation_direction` granularity.
- `run/eval/gold_review_sheet.py` reads agreement in the folded space:
  - `export` adds `other_label` and `agrees_direction`; `agrees` compares folded ids;
  - `agrees_direction` is filled only where the relation agrees, and a symmetric relation
    agrees in any direction;
  - `--equivalences` on `export` and `agreement` (the latter also takes `--kb-csv-path`);
  - `kappa_report(…, fold=)` adds `kappa_entity_id_folded` beside the raw κ;
  - `export` refuses to overwrite an existing sheet, which may hold verdicts.
- **Class views** (`pelinker/kb/classes.py`) decide what counts as one class of the KB,
  without editing the KB. Each is a projection of the pairs KB's own declarations:
  - `raw`: the matched label;
  - `rel`: the canonical relation;
  - `reldir`: the canonical relation plus the mention's direction relative to it.

  In `reldir`, a passive mention is `(R, inverse)` whether or not the KB holds a converse
  entry for `R`. Under raw labels it was its own class in one case and shared the active
  class in the other.

  `add_view_columns` adds `relation`, `relation_direction` and `entity_class` to a mention
  frame. It refuses labels the KB does not hold. Judgements about the KB (which entries
  mean the same thing) are deliberately not accepted, so they cannot reach training
  labels. `canonical_id_map`, `symmetric_ids` and `require_canonical_kb` moved here;
  `pelinker.eval.kb` re-exports them.
- `class_view` / `class_kb_path` on `ClusteringOptimizationConfig` and `LinkerFitConfig`;
  `--class-view` / `--class-kb-path` on `pelinker-model-selection`,
  `pelinker-dim-selection` and `pelinker-scale-curve`; and `class_view` / `class_kb_path`
  on `pelinker-fit`, where the KB path defaults to `kb_path`.
  - `load_selection_frame` applies the view.
  - The grid ARI (`evaluate_cluster_size_grid`) and the fit ARI
    (`compute_clustering_fit_metrics`) score against `entity_class` when it is present.
  - A view enters the search checkpoint fingerprint, with the KB by content hash. A `raw`
    run keeps the fingerprint it had before.
  - `scale_curve.json` records `class_view` and `class_kb_sha256`
    (`load_scale_curve_file`). `pelinker-fit scale_curve_path=` warns when the curve was
    measured under another view or another KB.
- Direction under a class view.
  - Under a class view, the fit's catalog composition is read between canonical
    relations: the two voices of one relation are one entity whose clusters differ in
    direction, not two entities a cluster merged.
  - Each catalog cluster carries `direction_mix` and `dominant_direction`
    (`kb_out.annotate_cluster_directions`, `cluster_direction_summary`).
  - `kb_out_to_reldir_map` returns (input-KB id, direction) per KB-out id.
  - `Linker.predict` and `/link` emit `direction_predicted` for a linker fitted with a
    view.
  - `/info` reports `emits_direction`.
  - The catalog's fit provenance records `class_view` and `class_kb_sha256`.
  - Mention `direction` and the view columns now travel into
    `Linker.training_cluster_frame`.
- `docs/user_guide/api.md`: the HTTP routes, request fields and entity-row fields,
  including how a KB-out id reaches the input KB.
- `run/analysis/weak_label_check.py` reports classes per view and the mention mass by
  direction relative to the canonical relation. A label the KB does not hold is now a
  violation.
- Gold evaluation pipeline (`run/eval/`, `pelinker/eval/`): document sampling with
  `primary` / `double` / `reserve` roles, LLM pre-annotation, a human review round trip
  with Cohen's κ, and reference baselines (lexical lemma, sentence-encoder k-NN, an LLM
  linker, and a fitted artifact) scored through one harness in two regimes — end-to-end
  span+link, and linking-only over gold spans. Documented in
  `docs/user_guide/evaluation.md`.
- `eval` extra carrying the LLM provider SDKs. The linker itself never calls an LLM; only
  the evaluation path does.
- `openai` joins `gemini` and `anthropic` in the `pelinker.eval.llm` provider seam. The
  agreement slice wants a second model *family*, and the LLM baseline a third model that
  did not annotate the gold, so one SDK was never enough. Credentials stay per provider
  (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` / `GOOGLE_API_KEY`) and the
  response cache is keyed on the provider, so one provider's answer is never replayed for
  another.
- `run/preprocessing/derive_inverse_pairs.py` links converse pairs across the whole KB —
  declared `owl:inverseOf` plus three surface-form rules, each recorded in
  `inverse_source` — and elects a canonical member per pair (`is_canonical`,
  `canonical_entity_id`), so a passive mention has exactly one valid encoding and
  orientation lives in `direction`.
- A curator review loop for those derived pairs: unreviewed proposals are exported to
  `<output>.pending_review.csv`, and `--review-csv` applies the verdicts — `accept` clears
  the flag, `reject` unlinks the pair so each member is its own canonical form again. An
  unreviewed wrong pair merges two distinct relations onto one id, and prompts, gold and
  scores would then all agree with the mistake.
- Symmetric relations: `extract_properties_ro.py` emits `is_symmetric` (declared
  `owl:SymmetricProperty`, or defined by the chain `inverse(P) ∘ P`), and the pairs KB
  carries it. The surface-form rules never pair a symmetric entry — "connected to" looks
  passive but has no converse. The annotation prompt marks symmetric labels, and
  `annotate_llm.py` sets an oriented answer on one to `symmetric`, flagged
  `direction_coerced`. Entries RO does not cover are marked symmetric through a curated
  list (`derive_inverse_pairs.py --symmetric-csv`, default `data/curated/symmetric.csv`).
- The passive surface rule recognises irregular participles ("bound by" ↔ "binds to"),
  not only `-ed` / `-en` forms.
- The curated KB carries converse entries (`X-ed by`) for the GeneWays verbs, so a
  passive mention matches its own entry and folds onto the active relation with
  `direction=inverse`; `stimulates` and `interrupts` are restored. The converse pairs go
  through the curator review loop like every other derived pair.
- `score_predictions_against_ground_truth` and both harness regimes take `canonicalize`,
  applied to predicted **and** gold ids after the KB-out → KB-in bridge.
- `reasoning_effort` in `pelinker.eval.llm.complete` (openai only) and
  `annotate_llm.py --reasoning-effort`. It is part of the cache key only when set, so
  existing caches replay unchanged, and it is added to the default annotator tag
  (`<model>@<effort>`).
- `annotate_llm.py` accepts an object wrapping the requested array
  (`{"annotations": [...]}`), since object-only JSON modes produce that shape. It also
  reports `duplicate_occurrence`, a mention re-emitted after every occurrence is taken,
  separately from `surface_not_found`, quoted text absent from the abstract.

### Fixed

- The direction head's per-cluster logistic regression is unweighted: class-balanced
  weights made a cluster almost entirely in one voice misread its majority. Refit to apply.
- Stage-A embedding on GPU routes spaCy's CuPy allocations through torch's memory pool,
  so the parse no longer runs out of memory beside the encoder's cache on a shared GPU.
- Stage-A embedding copies only the hidden states named by `layers_spec` off the encoder,
  and builds negative rows only for the sampled candidates; output is unchanged.
  `text_to_tokens_embeddings` and `process_text` take a required `layers`;
  `ReportBatch.get_text_embeddings()` no longer takes a layer spec.
- `load_models("bluebert")` loads again under transformers 5: its config names no
  `model_type`, so it is loaded with the BERT classes directly.
- Stage-(A) weak labels read an intransitive change verb ("levels increased") as
  `forward`. Relations listed in the new `data/curated/anticausative.csv` (pairs KB
  column `is_anticausative`) now read such a mention like an agentless passive
  (`surface_rule=anticausative`); `DETECTOR_VERSION` is 3. Re-embed to pick it up.
- Gold import kept the annotator's argument spans when a review fix changed
  `direction`; they are now dropped, and `.verification.json` counts them as
  `argument_spans_dropped`.
- Every canonical KB relation now has a definition. 71 had none, or only "inverse of X".
  `associated with` is defined as physical association. `activates`, `reverts`,
  `stimulates` and `suppresses` lost their narrow dictionary senses. The annotation prompt
  shows the definitions, so re-run annotation against the regenerated pairs KB; embeddings
  do not read definitions.
- Truncated LLM answers were cached as final. A response cut off at the output limit
  would replay on every later run as an unparsable document with no candidates, and
  raising the limit would not retry it. Reasoning models hit this because their hidden
  reasoning counts against the output limit. `pelinker.eval.llm` now raises
  `LLMIncompleteError` and caches nothing when the provider reports truncation (openai
  `status`, gemini `MAX_TOKENS`, anthropic `max_tokens`) or returns empty text.
  `annotate_llm.py` reports those documents as `truncated` and leaves them out of the
  output, so they are retried on the next run.

- Corpus embedding (`embed_kb_corpus`, `pelinker-fit` stage A) crashed at the second read
  buffer with "generator already executing": the stream that re-attaches the peeked
  first chunk closed over a variable later rebound to that same stream. Any input longer
  than one `input_buffer_rows` pass was affected. The stream is now built by a
  module-level `prepend_first`.

- Agreement (κ) is computed over the documents both annotators covered. It previously
  walked every document of the first annotator, so with a second annotator on the `double`
  slice alone — the normal case — each hit on an unannotated document counted as a
  disagreement and κ collapsed for a reason unrelated to agreement. The report now carries
  `n_docs_shared`, `n_only_a` and `n_only_b`.
- κ is symmetric: a span only the second annotator marked now enters as an explicit `∅` on
  the first annotator's side, so missing a mention and inventing one are penalized alike.
  The docstring had claimed this; only one direction was implemented.
- The review sheet surfaces spans only the second annotator proposed (`origin=other`), and
  `import` adopts the accepted ones from `--other`. Verified gold could previously never
  exceed the first annotator's recall.
- Review rows for documents the second annotator never saw read `not-covered` instead of
  an empty cell that looks like a disagreement.
- Baseline ids are scored in canonical space. Gold carries the canonical member of each
  converse pair while the baselines choose from the whole KB, so a correct "regulated by"
  link was scored as an error — measuring the vocabulary's redundancy rather than the
  system.
- The linking-only regime applies the KB-out → KB-in bridge, so a fitted artifact's minted
  ids are comparable there as they already were end-to-end.
- `.gitignore` no longer excludes the package source directory `pelinker/reports/`. The
  entry was the unanchored `reports/`, which matches a directory of that name at **any**
  depth, so four modules that ten others import were never in the repository and a fresh
  clone could not import `pelinker` at all. The pattern is now anchored to the repo root,
  where measurement output lives.
- `pelinker/reports/` and `pelinker/text/` gained `__init__.py`. As implicit namespace
  packages they imported fine but could not be collected by mkdocstrings, so
  `mkdocs build --strict` failed and their modules had no API reference pages.
- `run/loop.embed.kb.corpus.sh` invokes `uv run python` rather than bare `python`, so the
  batch grid uses the locked environment like every other entry point.
- Refusing a KB that predates the pair derivation now names the file that was passed, says
  that a `*.inverse.csv` is the derivation's *input*, and points at the sibling
  `*.pairs.csv` when one exists. Several usage blocks had shown exactly the KB the check
  rejects.

### Security

- Raised `transformers` to `>=5.5.0,<6`, closing GHSA-29pf-2h5f-8g72 (RCE, patched in
  5.3.0), GHSA-fgcw-684q-jj6r (arbitrary code execution in the LightGlue model loading
  path, patched in 5.5.0) and GHSA-69w3-r845-3855 (arbitrary code execution in `Trainer`).
- Raised the `torch` floor to `>=2.13.0` (GHSA-rrmf-rvhw-rf47, memory corruption in
  `torch.jit.script`), and relocked `pillow` 12.3.0 (13 advisories) and `setuptools`
  83.0.0 (GHSA-h35f-9h28-mq5c).
- Added `.github/dependabot.yml` (weekly `uv` and `github-actions` updates); there was no
  Dependabot configuration before.

### Changed

- `link_spans` no longer lets the negative screener make a given span abstain: the span is
  a predicate mention by assumption, so R1 and R2 apply only the OOV gate, the head and
  the threshold. `Linker.decide_rows` runs every gate on every row, and `RowDecision`'s
  `oov_pass`, `cluster_id` and `membership` are always set.

- Direction is decided per mention: a direction head (`pelinker.linker.direction_head`,
  `Linker.direction_head`) on the PCA output of each cluster replaces the cluster's
  dominant direction. `predict`, `/link`, `RowDecision` and `SpanLink` add
  `direction_score`, the probability of the emitted direction; `Linker.cluster_direction`
  is removed. The catalog's `dominant_direction` only describes the cluster.
- The fit report adds `direction_fidelity`: head and one-direction-per-cluster accuracy
  on the grouped holdout, in both predict modes.
- `run_baselines.py`: the linker's R2 direction is its decision on each span.
- `LINKER_FORMAT_VERSION` is 3, and `Linker.load` refuses every artifact of an older
  format (unstamped included) with a message to re-fit.
- `run_baselines.py`: `--regimes` takes `r1,r2,e2e` and replaces the linking-only regime
  with R2; the linker system decides on each gold span with `link_spans`, and R2 / E2E
  project its clusters through the canonical-space dominant map. `baseline_results.*` is
  replaced by `r1.*`, `r2.*`, `e2e.*`.
- TensorFlow and `tf-keras` moved from the core dependencies to the `parametric` extra
  (`pelinker[parametric]`). `manifold_kind="parametric"`, or loading an artifact with a
  ParametricUMAP, without it raises `ParametricUMAPUnavailableError` naming the extra.
- `predict_mode=compact` runs on standard UMAP (`transform` on new points) plus the MLP
  entity head; ParametricUMAP is opt-in with `manifold_kind=parametric` (new `pelinker-fit`
  override). Saved ParametricUMAP models still load (with the `parametric` extra).
- The compact entity head trains with HDBSCAN noise as a class, so compact predict abstains
  (cluster `-1`, omitted) where HDBSCAN would; its `score` is a regressor of HDBSCAN
  membership, so `thr_score` means the same in both predict modes. Head fitters take the
  teacher membership as an argument.
- `distillation_fidelity` adds `noise_recall`, `noise_precision` and `n_student_noise`;
  `score_corr_vs_teacher` now compares the membership score. Floors gate them by default:
  `distillation_min_noise_recall=0.5`, `distillation_min_noise_precision=0.9`,
  `distillation_min_score_corr=0.9` (`null` reports one ungated).
- `run/analysis/compact_predict_study.py` gates arm D (the compact default), measures every
  arm's emit rate at one `--emit-threshold`, and reports noise and score checks.
- `correlated with` (RO.0002610) is marked symmetric in `data/curated/symmetric.csv`,
  as its children `positively` / `negatively correlated with` are; the pairs KB is
  re-derived. A mention of it now reads `symmetric` under every class view.
- **Requires Python 3.11+** (was 3.10.6+): patched `keras` releases, pulled in by
  ParametricUMAP, no longer support 3.10.
- `uv.lock` is excluded from pre-commit; `toml-sort` is the only TOML formatter (with
  `tomlkit` pinned), so local and CI runs agree. CI installs with `uv sync --locked`.

- Corpus embedding spends less CPU time between encoder passes: spaCy runs batched via
  `nlp.pipe` without NER, lemma matching uses a per-holder index, and word→subword span
  mapping uses binary search. Output is unchanged.

- The `gpu` extra is split into `gpu-cu13` (PyPI torch + `cupy-cuda13x[ctk]`) and
  `gpu-cu12` (torch from the PyTorch `cu126` index + `cupy-cuda12x[ctk]`); they are
  mutually exclusive. Pick by the CUDA version `nvidia-smi` reports.

- **`pelinker-fit` and the selection CLIs default to `class_view=reldir`** and therefore
  need the pairs KB (`properties.synthesis.2.pairs.csv`): as `kb_path` for the fit, or as
  `--class-kb-path` for the searches. Pass `class_view=raw` / `--class-view raw` to
  reproduce earlier fits and searches exactly. Hyperparameters selected against raw labels
  do not carry over to a `reldir` fit, because the objective's reference partition
  differs.

- The gold sampler (`run/eval/sample_gold.py`) draws only eligible abstracts:
  publication year, length and sentence bounds, English, not a duplicate, and not in the
  fit corpus (`--exclude-corpus`). Each dropped row is counted by reason. It stratifies on
  mentions detected with the fit's own definition (`pelinker.text.mentions`) rather than
  raw lemma-window counts, which mostly tracked abstract length. Tail strata (rare labels)
  are over-allocated. Each document records its inclusion probability `p_incl`, and the
  sample grows in batches with `--extend` (stable ids, roles per batch).
  `run/eval/audit_sample.py` re-checks a sample and reports KB coverage per batch.
- Gold hits carry `surface_anchored`: `false` marks a paraphrase ("leads to" for
  `causes`), which is kept and scored as its own slice. `gold_review_sheet.py import`
  records each hit's `verdict` and writes `<output>.verification.json`: accept, fix and
  reject counts and the correction rate, split by anchored and paraphrase.
  `audit_sample.py` reports the paraphrase share and the verification summary.
- `run/analysis/weak_label_check.py`: acceptance check for a stage-(A) parquet. It fails
  on multi-labelled or nested spans, on relation/converse collisions, and on a symmetric
  relation with an inverse direction.
- `run/loop.embed.kb.corpus.sh` refuses to overwrite an existing parquet. It adds
  `--models`, `--layers`, `--max-input-buffers` and `--no-gpu`, fails fast, and warns when
  the KB has no `is_symmetric` column.
- `annotate_llm.py` rejects hits on verb-predicate labels whose span has no verb
  (`non_verbal`), after the response cache (`--verbal-only`, on by default).
- Weak supervision labels verb predicates from the dependency parse instead of lemma
  windows (`pelinker/text/predicates.py`). Each verb mention gets at most one KB label,
  chosen by voice: a passive mention takes the KB's converse entry ("activated by"), even
  with words between the verb and its agent or no agent at all, and falls back to the
  active entry with `direction=inverse` when the KB has no converse. Symmetric relations
  are never flipped; nouns ("controls") and prenominal modifiers without an object
  ("activated T cells", "binding sites") are not labelled. A label's preposition must
  attach to the verb — "developed complications" is not `develops from` — except the
  agent of a passive `by` label. The embedded span is the verb, extended to an adjacent label
  adverb ("negatively regulated") — the same kind of contiguous window prediction
  proposes, so prediction stays embedding-only. Non-verb labels ("part of") keep lexical
  matching, and every mention site keeps one label. Mention parquets gain `direction` and
  `surface_rule`. Hyperparameters selected on mentions extracted before this change were
  fitted to contradictory labels and should be re-selected.

- **BREAKING:** `min_cluster_size` selection is rebuilt. The DBCV+ARI objective was an
  arithmetic mean of two per-curve **min–max normalized** metrics, and min–max normalizes
  *range*, not noise: a metric that barely moved got its noise rescaled to match the other
  and then handed 50% of the objective. The combined std was also computed from the *raw*
  metrics while the mean used the normalized ones, so every consumer of that std — the
  `lower_bound` discount, the smoothing weights, the leaderboard tie-break, the persisted
  `score_std_at_chosen` — was mixing units.
  - `grid_objective` is now `dbcv_ari_geomean`: `sqrt(max(dbcv, 0) * max(ari, 0))`. Its
    ranking is invariant to rescaling either metric, so no normalization step is needed at
    all, and it is conjunctive — a high DBCV can no longer buy off a near-zero ARI.
    `dbcv_ari_mean_minmax` and `dbcv_ari_mean_raw` are removed.
  - Metrics are combined **per bootstrap sample and then pooled**, not pooled and then
    combined, so DBCV/ARI correlation is handled correctly and the samples stay paired.
  - The plateau/derivative selector is replaced by a one-standard-error rule using *paired*
    standard errors: take the argmax, then move to the largest `min_cluster_size` reachable
    through consecutive grid points within `grid_one_se_k` (default 1.0) standard errors of
    it. Uncertainty can now only break a statistical tie; it can never promote a point with
    a worse mean, which `mean - 1*std` did. `optimization_method`, `grid_plateau_fraction`
    and `grid_derivative_rel_tol` are removed; `grid_one_se_k`,
    `grid_one_se_contiguous` and `grid_one_se_min_samples` replace them.
  - The rule is skipped below `grid_one_se_min_samples` (default 6) bootstrap samples. A
    standard error estimated from three numbers is mostly noise; measured by
    leave-one-sample-out on this repo's grid exports, acting on it made the choice *less*
    reproducible, and the slide only starts paying for itself around 6–8 samples.
  - The rule narrows the leave-one-sample-out spread of the chosen `min_cluster_size`;
    measure it on your own grid exports with `pelinker-replot --grid-one-se-k`.
- **BREAKING:** the outer candidate ranking uses the same clipped geometric mean as the
  grid. It previously min–max normalized **across the leaderboard**, so adding an
  irrelevant candidate could reorder the good ones; scores are now computed per row and are
  comparable across runs. `attach_outer_scores` / `pick_best_row` lose `use_minmax`, and
  `CHECKPOINT_VERSION` is bumped to 2 because `singleton_scores_by_key` persists these
  values and a resumed v1 checkpoint would mix the two scales.
- Search summaries read **ARI at the pooled `min_cluster_size`**. DBCV was already read
  there, but ARI came from each sample's own best size, so `outer_score` combined two
  metrics measured at different hyperparameters.
- The combined-objective panel now renders in real runs. Runners passed
  `chosen_min_cluster_size` and no `grid_solve`, which suppressed the solve entirely, so
  the fourth axis shipped empty and titled "Grid objective (unavailable)" in every run
  except `pelinker-replot`. The panel also gained the ±1 SE band, the decision boundary,
  the tied grid points and the argmax marker; single-sample `plot_metrics` gained the panel
  and the chosen-value line; and the DBCV-vs-ARI scatter now draws the Pareto front.
- `pelinker-replot` gained `--grid-one-se-k` and no longer resets unrelated solver knobs to
  their defaults when only `--grid-cluster-count-reward` / `--grid-n-entities` are given.
- **BREAKING:** `pelinker`'s flat module layout is reorganised into domain subpackages —
  `core/`, `text/`, `data/`, `embed/`, `clustering/`, `screener/`, `linker/`, `kb/`,
  `search/`, `reports/`. Every import path under `pelinker.*` changed; the console-script
  entry points did not.
- `pelinker.analysis` is gone. It fused three unrelated concerns, now split into
  `text/lexical.py`, `screener/evaluation.py`, `clustering/metrics.py`,
  `data/frames.py` and `search/grid_solver.py`.
- `pelinker.io` is now `pelinker.data` — the old name shadowed the stdlib `io` module
  inside the package namespace.
- `pelinker.reporting` is split into `reports/schema.py` (the dataclasses),
  `reports/paths.py` (basenames and path builders), `reports/io.py` (JSON read/write)
  and `reports/summary.py` (flat-row aggregation).
- `pelinker.util` is split into `text/models.py`, `text/tokenize.py`,
  `text/chunking.py` and `text/embed.py`, plus `core/paths.py` and `kb/registry.py`.
- `ChunkMapper` and `ReportBatch` move from `core/onto.py` into `text/`. They called into
  the text pipeline from inside their methods purely to dodge the `util` ⇄ `onto` import
  cycle; that cycle is now gone and `core/onto.py` imports nothing from `pelinker`.
- **BREAKING:** the default spaCy pipeline is now `en_core_web_lg` instead of
  `en_core_web_trf`. `en_core_web_trf` requires `spacy-transformers`, which pins
  `transformers<4.53.3` and therefore cannot coexist with the patched `transformers`
  releases above. pelinker uses spaCy only for tokenization, `lemma_`, `tag_` and `pos_`,
  so a non-transformer pipeline covers the required surface — but POS/lemma accuracy
  differs, so re-score against `data/ground_truth` before relying on existing thresholds.
- Raised `sentence-transformers` to `>=5.6,<6`, the first release permitting
  `transformers` 5.x.

### Fixed

- `matplotlib`, `seaborn`, `plotly` and `pySankey` are imported at module level by
  library code but were declared only in the `dev` extra, so four of the seven console
  scripts (`pelinker-model-selection`, `-dim-selection`, `-replot`, `-scale-curve`)
  raised `ModuleNotFoundError` on a plain install. They are runtime dependencies now.
- The `dev` extra pins the `en_core_web_lg` wheel instead of relying on
  `spacy download`, which any subsequent `uv sync` prunes — silently re-skipping every
  test that needs the model.
- `ruff` was not reporting unused imports (no `[tool.ruff.lint]` section, so the
  pre-commit defaults applied); ~100 had accumulated. Now configured and cleaned.
- `pelinker-serves` segfaulted on import. TensorFlow (pulled in via `tf-keras` for
  ParametricUMAP) and torch's bundled `triton` conflict at the native level: whichever
  order left `triton.runtime` importing after TensorFlow crashed the interpreter.
  `pelinker/__init__.py` now imports torch and `triton.runtime` first.
- `text_to_tokens_embeddings` used `tokenizer.batch_encode_plus`, which was removed in
  transformers 5.x; it now uses the standard `tokenizer(...)` call. This path was not
  covered by CI because the tests exercising it skip when the spaCy model is absent.

### Removed

- `run/preprocessing/merge_properties.py` and `pelinker.kb.registry.fetch_latest_kb`: the
  curated KB is the defined input, and no run resolves a KB by version.
- `install-cuda121.sh`: GPU setup is `uv sync --extra gpu-cu13` or `--extra gpu-cu12`.
- `mypy` from the `dev` extra and the unused `.pylintrc` — neither was wired into
  pre-commit or CI.
- `pip` and a duplicate `cupy-cuda12x` from the runtime dependencies. `cupy` is not
  imported anywhere in the package; it remains available through the `gpu` extra.
