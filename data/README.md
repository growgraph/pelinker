# Property KB: where each file comes from

The linker, the gold annotation and the scoring all read one property vocabulary (the KB).
This page covers which files are sources, which are hand-curated, which are generated, and
what to re-run after an edit.

**Rule of thumb:** edit only the **curated** files. The pairs KB
(`derived/properties.synthesis.2.pairs.csv`) is always *generated*, so never edit it by
hand. Re-run `derive_inverse_pairs.py` after any curated edit.

```mermaid
---
config:
  flowchart:
    curve: catmullRom
---
flowchart TD
    subgraph RAW["raw/ — upstream sources"]
        RO_OWL["ro.owl<br/>Relations Ontology"]
        GOCAM["GO-CAMs.ttl.gz"]
        GW["properties.csv<br/>GeneWays verbs"]
    end

    subgraph EXTRACT["extraction — run/preprocessing/"]
        X_RO(["extract_properties_ro.py"])
        X_GO(["extract_properties_go.py"])
    end

    RO_OWL --> X_RO --> RO_CSV["derived/properties.ro.csv<br/>+ inverse_entity_id, is_symmetric"]
    X_RO -.->|"--output-path (scratch path)"| RO_SCRATCH["scratch RO table<br/>+ parent_entity_id"]
    GOCAM --> X_GO --> GO_CSV["derived/properties.go.csv"]
    RO_CSV -.->|"hand-selected"| SYN["derived/properties.synthesis.2.csv"]
    GW -.->|"hand-selected"| SYN

    subgraph CURATED["hand-curated — edit these"]
        SYN
        INV["derived/properties.synthesis.2.inverse.csv<br/>same rows + inverse_entity_id"]
        REVIEW["curated/inverse_pairs.review.csv<br/>accept / reject per derived pair"]
        SYMM["curated/symmetric.csv<br/>symmetric ids RO does not flag"]
        ANTI["curated/anticausative.csv<br/>relations whose verb alternates"]
        EPI["curated/epistemic.csv<br/>verbs that also mean 'find out'"]
        IDIOM["curated/idiom_prep.csv<br/>preposition that makes the verb an idiom"]
        READAS["curated/read_as.csv<br/>weak label recorded under another"]
        POLREV["curated/polarity.review.csv<br/>raise / lower families + opposite pairs, accept / reject"]
    end

    SYN <-.->|"kept in lockstep"| INV

    DERIVE(["derive_inverse_pairs.py"])
    INV --> DERIVE
    REVIEW -->|"--review-csv"| DERIVE
    SYMM -->|"--symmetric-csv"| DERIVE
    ANTI -->|"--anticausative-csv"| DERIVE
    EPI -->|"--epistemic-csv"| DERIVE
    IDIOM -->|"--idiom-prep-csv"| DERIVE
    READAS -->|"--read-as-csv"| DERIVE
    RO_CSV -->|"--ro-csv-path<br/>(is_symmetric)"| DERIVE

    DERIVE --> PAIRS[["derived/properties.synthesis.2.pairs.csv<br/>GENERATED — do not edit"]]
    DERIVE -.->|"only while pairs await a verdict"| PENDING["derived/…pairs.pending_review.csv"]
    PENDING -.->|"fill verdicts, copy rows in"| REVIEW

    DPAR(["derive_parents.py"])
    PAIRS -->|"--kb-csv-path<br/>(entity ids, read only)"| DPAR
    RO_SCRATCH -->|"--ro-csv-path"| DPAR
    DPAR --> PARENTS[["derived/properties.synthesis.2.parents.csv<br/>GENERATED — scoring only"]]

    DPOL(["derive_polarity_pairs.py"])
    POLREV --> DPOL
    PAIRS -->|"--kb-csv-path<br/>(ids and labels checked)"| DPOL
    DPOL --> POLPAIRS[["derived/polarity_pairs.csv<br/>GENERATED — scoring only"]]

    subgraph USE["consumers"]
        FIT(["pelinker-fit / embed_kb_corpus.py<br/>stage A: weak labels"])
        ANN(["run/eval/annotate_llm.py<br/>gold pre-annotation"])
        SAMPLE(["run/eval/sample_gold.py, audit_sample.py<br/>gold sampling + coverage"])
        EVAL(["run/eval/run_baselines.py,<br/>gold_review_sheet.py, dataset_stats.py"])
    end

    PAIRS -->|"kb_path="| FIT
    PAIRS -->|"--kb-csv-path"| ANN
    PAIRS -->|"--kb-csv-path"| EVAL
    PAIRS -->|"--kb-csv-path"| SAMPLE
    PARENTS -.->|"pelinker.kb.parents.load_parents"| SUBS(["subsumption check<br/>for merges in scoring"])
```

## Files

| File | Kind | What it holds |
|---|---|---|
| `raw/ro.owl`, `raw/GO-CAMs.ttl.gz`, `raw/properties.csv` | source | Upstream ontologies and the GeneWays verb list. Never edited. |
| `derived/properties.ro.csv` | generated (`extract_properties_ro.py`) | Every RO object property, its declared `owl:inverseOf` and `is_symmetric`. A property is symmetric when RO declares `owl:SymmetricProperty` or defines it by the chain `inverse(P) ∘ P`. The script also writes `parent_entity_id`: every direct named `rdfs:subPropertyOf` parent, sorted by id and joined with `\|` (`owl:topObjectProperty` and anonymous parents are skipped). The committed table predates that column and is kept as it is; write a fresh extraction to a scratch path for `derive_parents.py`. |
| `derived/properties.synthesis.2.csv` | **curated** | The vocabulary: `entity_id,label,description,example`. Every canonical relation needs a `description` that states its sense: the annotation prompt and the reviewer judge each mention against it, so an empty one or "inverse of X" leaves nothing to test. It is the defined input: verbal RO object properties and GeneWays verbs selected by hand, plus the converses minted for those verbs; no script regenerates it. Every run names it by path and records its sha256 (`kb_sha256` in a report, `provenance.kb_in.sha256` in a fit's catalog). Uses CRLF line endings, so keep them when editing. |
| `derived/properties.synthesis.2.inverse.csv` | **curated** | The same rows in the same order, plus `inverse_entity_id` for declared RO inverses. It is the input to the pair derivation. Any row added, removed or relabelled in `synthesis.2.csv` must be changed here too. |
| `curated/inverse_pairs.review.csv` | **curated** | Verdicts on converse pairs found by surface rules: `accept` keeps the pair; `reject` unlinks it, so each member becomes its own canonical form. Keyed on the unordered id pair. Rows with no verdict count as unreviewed. |
| `curated/symmetric.csv` | **curated** | Extra symmetric ids for entries RO does not flag (GeneWays and PEL verbs). Added to RO's flags. The derivation refuses an id that is not in the KB. |
| `curated/anticausative.csv` | **curated** | Relations whose verb is also used intransitively with the changed thing as subject ("A increases B" / "B increases"). The flag goes on both members of the pair; the weak labeller reads such an intransitive mention with its subject in the object role. The derivation refuses an id that is not in the KB. |
| `curated/epistemic.csv` | **curated** | Relations whose verb also means "find out" ("levels were determined", "to determine whether"). The flag goes on both members of the pair; the weak labeller drops a mention that reads as an inquiry (a passive, a clausal complement, a first-person subject, a purpose infinitive). The derivation refuses an id that is not in the KB. |
| `curated/idiom_prep.csv` | **curated** | `entity_id,label,prep`: a preposition that turns the relation's verb into an idiom outside the relation ("controlling for age"). Set on both members of the pair; the weak labeller drops a mention whose verb takes it. The derivation refuses an id that is not in the KB. |
| `curated/read_as.csv` | **curated** | `entity_id` → `read_as_entity_id`: the weak labeller records a mention of the first relation under the second ("associated with" → "correlated with"). The derivation refuses a target that is unknown or not canonical, a source with a converse, and a pair that differ in symmetry. |
| `curated/equivalences.csv` | **curated**, scoring only | Identities the KB implies but does not declare (`tier=kb_implied`), such as a converse minted for a verb later marked symmetric. Read by the scoring reference (`pelinker/eval/reference.py`) and the review sheet's agreement; never by the derivation or the fit, so it cannot change training labels. |
| `derived/properties.synthesis.2.pairs.csv` | **generated** (`derive_inverse_pairs.py`) | The KB every consumer reads. Adds `inverse_entity_id`, `inverse_label`, `inverse_source`, `needs_review`, `is_symmetric`, `is_anticausative`, `is_epistemic`, `idiom_prep`, `read_as_entity_id`, `is_canonical`, `canonical_entity_id`. |
| `derived/properties.synthesis.2.parents.csv` | **generated** (`derive_parents.py`), scoring only | `entity_id,parent_entity_id,in_kb`: one row per pairs-KB entry in KB order (`parent_entity_id` empty when it has none), then one row per RO ancestor outside the KB (`in_kb=False`), so the transitive closure between KB relations stays intact. Parents are direct, `\|`-joined, by KB entity id (not mapped to the canonical member). Kept out of the pairs KB, which stays byte-identical when parents change. Read through `pelinker.kb.parents` (`load_parents`, `in_subsumption`) to corroborate a merge of two relations as subsumption; the derivation, class views and fit never read it. |
| `curated/polarity.review.csv` | **curated**, scoring only | `kind,entity_id,label,family,opposite_entity_id,opposite_label,suggested,verdict,note`. `family` rows put a relation in the `raise` or `lower` family (its effect on the level or activity of its object); `pair` rows name two relations opposite outside those families. `verdict` is `accept` or `reject`; `suggested` is a drafted proposal, not a verdict. |
| `derived/polarity_pairs.csv` | **generated** (`derive_polarity_pairs.py`), scoring only | `label,opposite_label,entity_id,opposite_entity_id,source`: every accepted `raise` × `lower` combination plus every accepted explicit pair, one row per unordered pair. The derivation refuses a row without a verdict and an id or label that disagrees with the pairs KB. Read by the polarity checks of the revision curve and the revision controls; never by the fit. |
| `derived/properties.synthesis.2.pairs.pending_review.csv` | generated | Pairs still awaiting a verdict. Deleted automatically once none are left. |
| `derived/properties.synthesis.{0,1}.csv`, `*.diverse.csv`, `selected_verbial_props_0.csv` | legacy / derived variants | Older vocabulary versions and entity subsets. Not read by the gold pipeline. |
| `ground_truth/`, `test/` | fixtures | Test and sample data. |

## What the pair derivation does

`run/preprocessing/derive_inverse_pairs.py` reads the four inputs in the diagram and, for
every KB row:

1. **Symmetry.** Sets `is_symmetric` from RO's flag or the curated list. A symmetric
   relation reads the same from either end ("interacts with"), so it never gets a converse
   partner.
2. **Converse pairs.** Links each entry to its converse partner, recording the rule in
   `inverse_source`:
   - `ro`: a declared `owl:inverseOf`. Authoritative.
   - `has_of`: `has X` ↔ `X of`.
   - `passive_by`: `X-ed by` ↔ the active entry with the same verb lemma. Irregular
     participles count ("bound by" ↔ "binds to").
   - `passive_prep`: the same for other prepositions ("expressed in" ↔ "expresses").

   The last three are proposals and stay `needs_review` until the review sheet gives a
   verdict.
3. **Canonical member.** Elects one canonical member per pair: the active surface form
   ("regulates", not "regulated by"). Orientation then lives in a separate `direction`
   field (`forward`, `inverse`, `symmetric`, `na`), so a passive mention has exactly one
   encoding.

## Who reads the pairs KB, and why

- **Gold annotation** (`annotate_llm.py`) offers the model **canonical labels only**, with
  symmetric ones marked. A converse-form answer is folded onto its canonical id with the
  direction flipped.
- **Scoring** (`run_baselines.py`, the harness) compares ids in canonical space on both
  sides. A system that answers "regulated by" where gold says (`regulates`, inverse)
  picked the right relation.
- **Training, stage (A)** (`pelinker-fit kb_path=…pairs.csv`) labels each verb mention from
  the dependency parse, one label per mention, chosen by voice: "X is activated by Y" →
  `activated by`. Symmetric relations are never flipped. Pass the pairs KB rather than
  `synthesis.2.csv`, because the plain file carries no `is_symmetric`.

## Recipes

**Add or rename a relation.** Edit the row in both `synthesis.2.csv` and
`synthesis.2.inverse.csv`, keeping the same id and position, then run the derivation.
Mint new ids above the highest existing `PEL.*`.

**Review derived pairs.** Run the derivation. Copy the rows of `*.pending_review.csv` into
`curated/inverse_pairs.review.csv`, fill `verdict` (`accept` / `reject`) and add a `note` on
anything non-obvious. Then run the derivation again until nothing is pending.

**Mark a relation symmetric.** Add `entity_id,label,note` to `curated/symmetric.csv`, then
run the derivation. A symmetric entry loses any surface-rule pairing, so no reject verdict
is needed for it.

**Mark a relation anticausative.** Add `entity_id,label,note` to
`curated/anticausative.csv` when the intransitive subject of its verb is the thing that
changes ("levels increased"), not a causer with the object left out. Then run the
derivation and re-embed: the weak labels of such mentions change direction.

**Mark a relation epistemic.** Add `entity_id,label,note` to `curated/epistemic.csv` when
its verb is also used for finding something out. Then run the derivation and re-embed:
those mentions leave the weak labels.

**Mark an idiom preposition.** Add `entity_id,label,prep,note` to
`curated/idiom_prep.csv` when the verb with that preposition means something else
("control for" = adjust for). Then run the derivation and re-embed.

**Record a relation under another.** Add a row to `curated/read_as.csv` when the weak
labeller's reading of a label belongs to another relation in most of the corpus. Then run
the derivation and re-embed. The source keeps its own entry in the KB, so the annotation
prompt and the scoring are unchanged.

**Regenerate RO flags after updating `raw/ro.owl`.** `rdflib` is in the `preprocess`
extra:

```bash
uv run --with 'rdflib>=7.0' python run/preprocessing/extract_properties_ro.py
```

**Run the derivation.** The defaults point at the files above:

```bash
uv run python run/preprocessing/derive_inverse_pairs.py
```

Check the log: `Needing review: 0` means the pairs KB is ready to annotate against.

**Regenerate the parents side table** after the KB's ids or `raw/ro.owl` change. The RO
extraction goes to a scratch path, and the pairs KB is only read:

```bash
uv run --with 'rdflib>=7.0' python run/preprocessing/extract_properties_ro.py \
  --output-path <scratch>/properties.ro.csv
uv run python run/preprocessing/derive_parents.py --ro-csv-path <scratch>/properties.ro.csv
```

A change to the parents table alone invalidates nothing below except the subsumption
check in scoring: the annotation prompt, the weak labels and the class views never read it.

## What an edit invalidates

Any change that alters the canonical label list also changes the text of the annotation
prompt. That covers a label, a description (shown as each label's definition), a
canonical member, a symmetric flag or a pair verdict.

- **LLM annotation cache:** misses for every document, so re-run `annotate_llm.py`.
  Existing `gold.*.json` files were built against the old KB.
- **Embedding parquets** from stage (A): their weak labels and `direction` were assigned
  against the old KB, so re-embed before re-selecting hyperparameters and fitting.
- **Scores** are comparable only between runs built on the same pairs KB.
