"""Blind revision sheet: export, the two-stage split flow, import to tier 2, κ subset."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from pelinker.eval.reference import (
    combine_equivalences,
    load_adjudicated_merges,
    load_equivalences,
    load_reference,
    load_senses,
)
from pelinker.kb.ground_truth import load_ground_truth_spans
from pelinker.kb.pair_pool import build_pool, export_pool

_MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "run" / "eval" / "revision_sheet.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("revision_sheet", _MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


rs = _load_module()

LABELS = {
    "R1": "activates",
    "R1i": "activated by",
    "R2": "stimulates",
    "R3": "inhibits",
    "R4": "binds",
    "R5": "triggers",
    "R6": "induces",
    "R7": "regulates",
    "K1": "associated with",
    "K2": "associates",
}
SOURCES = {
    "linker_mcs20": [("R1", "R2"), ("R1", "R3")],
    "shared_lemma": [("R5", "R6")],
    "random_ctrl": [("R4", "R7"), ("R2", "R6"), ("R3", "R4")],
}


def _kb(tmp_path: Path) -> Path:
    ids = list(LABELS)
    frame = pd.DataFrame(
        {
            "entity_id": ids,
            "label": [LABELS[i] for i in ids],
            "description": [f"description of {LABELS[i]}" for i in ids],
            "is_symmetric": [False] * len(ids),
            "is_canonical": [i != "R1i" for i in ids],
            "canonical_entity_id": ["R1" if i == "R1i" else i for i in ids],
        }
    )
    path = tmp_path / "kb.pairs.csv"
    frame.to_csv(path, index=False)
    return path


def _mention(pmid: str, label: str, **extra: object) -> tuple[dict, dict]:
    text = f"The kinase {label} the receptor in cells."
    row = {"pmid": pmid, "a_abs": 11, "b_abs": 11 + len(label), "entity": label}
    row.update(extra)
    return row, {"pmid": pmid, "text": text}


@pytest.fixture
def inputs(tmp_path: Path) -> dict[str, Path]:
    kb = _kb(tmp_path)
    mentions, texts, grid = [], [], []
    n = 0
    for entity_id, label in LABELS.items():
        if entity_id in ("K1", "K2"):
            continue
        for i in range(15):
            row, text = _mention(f"d{n}", label, cluster_score=i / 15)
            mentions.append(row)
            texts.append(text)
            if entity_id == "R7":
                for mcs, cluster in ((5, 1 + i % 2), (10, 9)):
                    grid.append(
                        {
                            **row,
                            "relation": label,
                            "relation_direction": "forward",
                            "cluster": cluster,
                            "min_cluster_size": mcs,
                        }
                    )
            n += 1
    pd.DataFrame(mentions).to_parquet(tmp_path / "mentions.parquet", index=False)
    pd.DataFrame(grid).to_parquet(tmp_path / "grid.parquet", index=False)
    pd.DataFrame(texts).to_json(tmp_path / "texts.jsonl", orient="records", lines=True)
    pd.DataFrame(
        [{"relation": "R7", "cluster_ids": "1;2", "min_cluster_size": 5}]
    ).to_csv(tmp_path / "splits.csv", index=False)
    pool = build_pool(SOURCES, seed=3)
    export_pool(pool, tmp_path / "pool.sheet.csv", tmp_path / "pool.key.csv", seed=3)
    pd.DataFrame(
        [{"entity_id": "K1", "equivalent_to": "K2", "tier": "kb_implied", "note": ""}]
    ).to_csv(tmp_path / "equivalences.csv", index=False)
    gold = [
        {
            "doc_id": 7,
            "text": "Insulin regulates glucose. Insulin regulates the gene.",
            "ground_truth": [
                {"a": 8, "b": 17, "entity_id": "R7", "direction": "forward"},
                {"a": 35, "b": 44, "entity_id": "R7", "direction": "forward"},
            ],
        },
        {
            "doc_id": 8,
            "text": "TNF regulates apoptosis and activates NF-kB.",
            "ground_truth": [
                {"a": 4, "b": 13, "entity_id": "R7", "direction": "forward"},
                {"a": 28, "b": 37, "entity_id": "R1", "direction": "forward"},
            ],
        },
    ]
    (tmp_path / "gold.json").write_text(json.dumps(gold))
    return {
        "kb": kb,
        "mentions": tmp_path / "mentions.parquet",
        "grid": tmp_path / "grid.parquet",
        "texts": tmp_path / "texts.jsonl",
        "splits": tmp_path / "splits.csv",
        "sheet": tmp_path / "pool.sheet.csv",
        "key": tmp_path / "pool.key.csv",
        "equivalences": tmp_path / "equivalences.csv",
        "gold": tmp_path / "gold.json",
        "root": tmp_path,
    }


def _invoke(*args: object) -> None:
    result = CliRunner().invoke(rs.main, [str(a) for a in args])
    assert result.exit_code == 0, result.output + repr(result.exception)


def _invoke_fails(*args: object) -> str:
    result = CliRunner().invoke(rs.main, [str(a) for a in args])
    assert result.exit_code != 0
    return result.output


def _export(inputs: dict[str, Path], *, kappa_n: int = 3) -> Path:
    out = inputs["root"] / "sheet"
    _invoke(
        "export",
        "--pool-sheet", inputs["sheet"],
        "--mentions", inputs["mentions"],
        "--texts", inputs["texts"],
        "--splits", inputs["splits"],
        "--split-labels", inputs["grid"],
        "--kb-csv-path", inputs["kb"],
        "--out-dir", out,
        "--k", 4,
        "--kappa-n", kappa_n,
    )  # fmt: skip
    return out


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str).fillna("")


def test_export_hides_sources_and_halves(inputs: dict[str, Path]) -> None:
    out = _export(inputs)

    merges = _read(out / "merges.tsv")
    assert list(merges["pair_id"]) == list(pd.read_csv(inputs["sheet"])["pair_id"])
    for name in (
        "merges.tsv",
        "merge_exemplars.tsv",
        "splits.tsv",
        "split_exemplars.tsv",
    ):
        frame = _read(out / name)
        assert not {"sources", "drawn_by", "half"} & set(frame.columns)
        text = frame.to_csv()
        for tag in [*SOURCES, "dev", "report"]:
            assert tag not in text
    assert set(merges["verdict"]) == {""}
    assert (merges[["label_a", "description_a"]] != "").all().all()


def test_exemplars_are_drawn_per_side_and_stratified(inputs: dict[str, Path]) -> None:
    out = _export(inputs)

    exemplars = _read(out / "merge_exemplars.tsv")
    per_side = exemplars.groupby(["item_id", "side"]).size()
    assert (per_side == 4).all()
    assert set(exemplars["sampling"]) == {"stratified:cluster_score"}
    assert exemplars["context"].str.contains("【").all()
    # A converse-member mention reads as its canonical relation, inverse.
    r1 = exemplars.loc[exemplars["relation"] == "R1"]
    assert set(r1["surface"]) <= {"activates", "activated by"}


def test_split_sides_come_from_the_split_size_only(inputs: dict[str, Path]) -> None:
    out = _export(inputs)

    splits = _read(out / "splits.tsv")
    assert splits[["relation", "n_sides"]].values.tolist() == [["R7", "2"]]
    exemplars = _read(out / "split_exemplars.tsv")
    assert sorted(exemplars["side"].unique()) == ["1", "2"]
    assert len(exemplars) == 8


def test_split_rows_keep_the_class_they_were_clustered_under(
    inputs: dict[str, Path],
) -> None:
    # The labels carry the class (relation, relation_direction) but not the matcher's
    # direction; an inverse split is read as stored, not re-derived as forward.
    grid = pd.read_parquet(inputs["grid"])
    grid["relation_direction"] = "inverse"
    grid.to_parquet(inputs["grid"], index=False)
    pd.DataFrame(
        [
            {
                "relation": "R7",
                "cluster_ids": "1;2",
                "direction": "inverse",
                "min_cluster_size": 5,
            }
        ]
    ).to_csv(inputs["splits"], index=False)

    out = _export(inputs)

    exemplars = _read(out / "split_exemplars.tsv")
    assert len(exemplars) == 8
    assert set(exemplars["direction"]) == {"inverse"}


def test_split_labels_without_their_class_are_refused(
    inputs: dict[str, Path],
) -> None:
    grid = pd.read_parquet(inputs["grid"]).drop(columns=["relation_direction"])
    grid.to_parquet(inputs["grid"], index=False)

    output = _invoke_fails(
        "export",
        "--pool-sheet", inputs["sheet"],
        "--mentions", inputs["mentions"],
        "--texts", inputs["texts"],
        "--splits", inputs["splits"],
        "--split-labels", inputs["grid"],
        "--kb-csv-path", inputs["kb"],
        "--out-dir", inputs["root"] / "sheet",
        "--kappa-n", 3,
    )  # fmt: skip

    assert "relation_direction" in output


def test_kappa_subset_is_a_blank_copy_of_some_pairs(inputs: dict[str, Path]) -> None:
    out = _export(inputs, kappa_n=3)

    kappa = _read(out / "kappa" / "merges.tsv")
    merges = _read(out / "merges.tsv")
    assert len(kappa) == 3
    assert set(kappa["pair_id"]) <= set(merges["pair_id"])
    assert set(kappa["verdict"]) == {""}
    kappa_exemplars = _read(out / "kappa" / "merge_exemplars.tsv")
    assert set(kappa_exemplars["item_id"]) == set(kappa["pair_id"])


def test_the_pool_key_is_refused_as_a_sheet(inputs: dict[str, Path]) -> None:
    output = _invoke_fails(
        "export",
        "--pool-sheet", inputs["key"],
        "--mentions", inputs["mentions"],
        "--texts", inputs["texts"],
        "--kb-csv-path", inputs["kb"],
        "--out-dir", inputs["root"] / "leak",
    )  # fmt: skip
    assert "blind sheet" in output


MERGE_CALLS = {
    ("R1", "R2"): ("synonym", ""),
    ("R2", "R6"): ("synonym", ""),
    ("R5", "R6"): ("subsumption", "b"),  # triggers ⊂ induces
    ("R1", "R3"): ("polarity", ""),
    ("R4", "R7"): ("distinct", ""),
    ("R3", "R4"): ("undecidable-in-text", ""),
}


def _fill_merges(path: Path, calls: dict[tuple[str, str], tuple[str, str]]) -> None:
    frame = _read(path)
    for i, row in frame.iterrows():
        verdict, broader = calls[(row["relation_a"], row["relation_b"])]
        frame.loc[i, "verdict"] = verdict
        frame.loc[i, "broader"] = broader
    frame.to_csv(path, sep="\t", index=False)


def _fill_splits(path: Path, verdict: str, glosses: str) -> None:
    frame = _read(path)
    frame["verdict"] = verdict
    frame["glosses"] = glosses
    frame.to_csv(path, sep="\t", index=False)


def _senses_sheet(inputs: dict[str, Path], sheet: Path) -> Path:
    output = sheet / "senses.tsv"
    _invoke(
        "export-senses",
        "--splits-sheet", sheet / "splits.tsv",
        "--gold", inputs["gold"],
        "--kb-csv-path", inputs["kb"],
        "--output", output,
    )  # fmt: skip
    return output


def test_split_senses_are_assigned_blind_to_the_clusters(
    inputs: dict[str, Path],
) -> None:
    sheet = _export(inputs)
    _fill_splits(
        sheet / "splits.tsv", "polysemy", "lvl: controls a level; act: modulates"
    )

    senses = _read(_senses_sheet(inputs, sheet))

    assert len(senses) == 3  # every gold mention of R7, none of R1
    assert not {"cluster", "side", "cluster_ids"} & set(senses.columns)
    assert set(senses["sense"]) == {""}
    assert senses["itext"].tolist() == ["0", "0", "1"]  # the gold loader's span key


def _import(inputs: dict[str, Path], sheet: Path, **extra: Path) -> Path:
    out = inputs["root"] / "tier2"
    args: list[object] = [
        "import",
        "--merges", sheet / "merges.tsv",
        "--kb-csv-path", inputs["kb"],
        "--equivalences", inputs["equivalences"],
        "--out-dir", out,
    ]  # fmt: skip
    for name, path in extra.items():
        args += [f"--{name.replace('_', '-')}", path]
    _invoke(*args)
    return out


def test_round_trip_writes_tier2_that_load_reference_reads(
    inputs: dict[str, Path],
) -> None:
    sheet = _export(inputs, kappa_n=3)
    _fill_merges(sheet / "merges.tsv", MERGE_CALLS)
    _fill_splits(
        sheet / "splits.tsv", "polysemy", "lvl: controls a level; act: modulates"
    )
    senses_path = _senses_sheet(inputs, sheet)
    senses = _read(senses_path)
    senses["sense"] = ["lvl", "act", "unclear"]
    senses.to_csv(senses_path, sep="\t", index=False)
    second = sheet / "kappa" / "merges.tsv"
    second_calls = dict(MERGE_CALLS)
    first = _read(second).iloc[0]
    pair = (first["relation_a"], first["relation_b"])
    changed = "distinct" if MERGE_CALLS[pair][0] != "distinct" else "polarity"
    second_calls[pair] = (changed, "")
    _fill_merges(second, second_calls)

    out = _import(
        inputs,
        sheet,
        splits_sheet=sheet / "splits.tsv",
        senses=senses_path,
        kappa_merges=second,
    )

    kb = pd.read_csv(inputs["kb"])
    tier2 = load_adjudicated_merges(out / "equivalences.tier2.csv", kb=kb)
    equivalences = combine_equivalences(
        load_equivalences(inputs["equivalences"], kb=kb), tier2
    )
    syn = load_reference(kb, "adj_syn", equivalences=equivalences)
    sub = load_reference(kb, "adj_syn_sub", equivalences=equivalences)
    as_kb = load_reference(kb, "kb", equivalences=equivalences)
    assert syn.relation_of("R2") == "R1" and syn.relation_of("R6") == "R1"
    assert syn.relation_of("R5") == "R5"
    assert sub.relation_of("R5") == "R1"  # triggers ⊂ induces ≡ activates
    assert syn.relation_of("K1") == "K2"  # tier 1, read beside tier 2
    assert as_kb.relation_of("R2") == "R2"
    assert syn.relation_of("R3") == "R3"  # polarity is not an identity

    senses_map = load_senses(
        out / "senses.csv", spans=load_ground_truth_spans(inputs["gold"])
    )
    assert senses_map == {(0, 8, 17): "lvl", (0, 35, 44): "act"}
    with_senses = load_reference(kb, "adj_syn", senses=senses_map)
    assert (
        with_senses.class_of("R7", "forward", granularity="relation", span=(0, 8, 17))
        == "R7#lvl"
    )

    summary = json.loads((out / "import.json").read_text())
    assert summary["agreement"]["typed"]["n_items_shared"] == 3
    assert summary["agreement"]["typed"]["n_agree"] == 2
    verdicts = pd.read_csv(out / "verdicts.csv")
    assert set(verdicts["kind"]) == {"merge", "split"}


def test_every_row_needs_a_decision(inputs: dict[str, Path]) -> None:
    sheet = _export(inputs)

    output = _invoke_fails(
        "import",
        "--merges", sheet / "merges.tsv",
        "--kb-csv-path", inputs["kb"],
        "--out-dir", inputs["root"] / "tier2",
    )  # fmt: skip
    assert "explicit decision" in output


@pytest.mark.parametrize(
    ("calls", "message"),
    [
        ({("R5", "R6"): ("subsumption", "")}, "broader = a or b"),
        ({("R4", "R7"): ("distinct", "a")}, "subsumption only"),
        (
            {("R4", "R7"): ("subsumption", "b"), ("R3", "R4"): ("subsumption", "b")},
            None,  # R4 ⊂ R7 and R3 ⊂ R4: a chain, accepted
        ),
        (
            {("R1", "R2"): ("subsumption", "b"), ("R1", "R3"): ("subsumption", "b")},
            "two broader",
        ),
    ],
)
def test_merge_verdicts_are_checked(
    inputs: dict[str, Path], calls: dict, message: str | None
) -> None:
    sheet = _export(inputs)
    filled = {pair: ("distinct", "") for pair in MERGE_CALLS} | calls
    _fill_merges(sheet / "merges.tsv", filled)

    if message is None:
        _import(inputs, sheet)
        return
    output = _invoke_fails(
        "import",
        "--merges", sheet / "merges.tsv",
        "--kb-csv-path", inputs["kb"],
        "--out-dir", inputs["root"] / "tier2",
    )  # fmt: skip
    assert message in output


def test_a_subsumption_cycle_does_not_reach_a_reference(
    inputs: dict[str, Path],
) -> None:
    kb = rs.Kb.read(str(inputs["kb"]))
    cycle = {
        "p1": rs.MergeVerdict("p1", "R4", "R7", "subsumption", "b", ""),
        "p2": rs.MergeVerdict("p2", "R3", "R7", "subsumption", "a", ""),
        "p3": rs.MergeVerdict("p3", "R3", "R4", "subsumption", "b", ""),
    }
    path = inputs["root"] / "cycle.csv"
    rs.tier2_equivalences(cycle, kb, None).to_csv(path, index=False)

    with pytest.raises(ValueError, match="cycle"):
        load_reference(
            kb.frame,
            "adj_syn_sub",
            equivalences=load_equivalences(path, kb=kb.frame),
        )


@pytest.mark.parametrize(
    ("verdict", "glosses", "message"),
    [
        ("polysemy", "lvl: controls a level", "two or more glosses"),
        ("topic", "lvl: controls a level", "polysemy only"),
        ("polysemy", "lvl controls; act: modulates", "'<id>: <gloss>'"),
        ("polysemy", "unclear: x; act: modulates", "reserved"),
    ],
)
def test_split_glosses_are_checked(
    inputs: dict[str, Path], verdict: str, glosses: str, message: str
) -> None:
    sheet = _export(inputs)
    _fill_splits(sheet / "splits.tsv", verdict, glosses)

    output = _invoke_fails(
        "export-senses",
        "--splits-sheet", sheet / "splits.tsv",
        "--gold", inputs["gold"],
        "--kb-csv-path", inputs["kb"],
        "--output", sheet / "senses.tsv",
    )  # fmt: skip
    assert message in output


def test_polysemy_needs_its_sense_sheet_and_valid_senses(
    inputs: dict[str, Path],
) -> None:
    sheet = _export(inputs)
    _fill_merges(sheet / "merges.tsv", MERGE_CALLS)
    _fill_splits(
        sheet / "splits.tsv", "polysemy", "lvl: controls a level; act: modulates"
    )
    base = [
        "import",
        "--merges", sheet / "merges.tsv",
        "--splits-sheet", sheet / "splits.tsv",
        "--kb-csv-path", inputs["kb"],
        "--out-dir", inputs["root"] / "tier2",
    ]  # fmt: skip
    assert "--senses" in _invoke_fails(*base)

    senses_path = _senses_sheet(inputs, sheet)
    senses = _read(senses_path)
    senses["sense"] = ["lvl", "other", "unclear"]
    senses.to_csv(senses_path, sep="\t", index=False)
    assert "sense must be one of" in _invoke_fails(*base, "--senses", senses_path)


def test_agreement_reports_typed_and_accepted_kappa(inputs: dict[str, Path]) -> None:
    sheet = _export(inputs, kappa_n=6)
    _fill_merges(sheet / "merges.tsv", MERGE_CALLS)
    other = dict(MERGE_CALLS)
    other[("R1", "R2")] = ("subsumption", "a")  # typed disagreement, both accept
    other[("R3", "R4")] = ("distinct", "")  # typed disagreement, neither accepts
    _fill_merges(sheet / "kappa" / "merges.tsv", other)

    result = CliRunner().invoke(
        rs.main,
        [
            "agreement",
            "--merges", str(sheet / "merges.tsv"),
            "--other", str(sheet / "kappa" / "merges.tsv"),
        ],
    )  # fmt: skip

    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["typed"]["n_agree"] == 4
    assert report["accepted"]["n_agree"] == 6
    assert report["accepted"]["kappa"] == pytest.approx(1.0)
