#!/usr/bin/env python3
"""Compare legacy vs compact predict paths (manifold + entity head) for quality/size gates.

Arms
----
A legacy:       standard UMAP + HDBSCAN approximate_predict
B compact:      ParametricUMAP + MLP head (``manifold_kind='parametric'``, opt-in)
C iso-manifold: ParametricUMAP + HDBSCAN approximate_predict
D iso-head:     standard UMAP + MLP head (the ``predict_mode='compact'`` default)
E linear:       ParametricUMAP + LinearSVC head (underfit control)

Every head has a noise class and regresses HDBSCAN membership, which is its score.
Gates compare **entity-id** decisions (majority-vote cluster→entity on train) vs arm A
on non-noise holdout rows, and emit rates at the same ``--emit-threshold``;
``summary.json`` gates arm D, the compact default. Noise recall, noise precision and the
score correlation with A's membership are reported, not gated.
The parametric arms need the ``parametric`` extra. Prefer a real mention parquet over
synthetic blobs.

Example
-------
uv run python run/analysis/compact_predict_study.py \\
  --embeddings-parquet data/derived/res_pubmedbert_1.parquet \\
  --report-dir /tmp/compact_study \\
  --min-cluster-size 20 \\
  --max-rows 20000
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import hdbscan
import joblib
import numpy as np
import pandas as pd
from hdbscan import approximate_predict
from sklearn.metrics import adjusted_rand_score

from pelinker.core.config import TransformConfig
from pelinker.clustering.fit import fit_manifold_clustering
from pelinker.linker.distillation import (
    cluster_to_entity_map,
    grouped_holdout_split,
    labels_to_entities,
)
from pelinker.linker.entity_head import (
    EntityHead,
    fit_linear_svc_entity_head,
    fit_mlp_entity_head,
)
from pelinker.core.onto import NEGATIVE_LABEL
from pelinker.clustering.transform import (
    EmbeddingTransformer,
    is_parametric_umap,
    save_clustering_manifold,
)


@dataclass(frozen=True)
class ArmResult:
    name: str
    agreement_vs_a: float
    ari_vs_a: float
    emit_rate: float
    score_corr_vs_a: float
    noise_recall_vs_a: float
    noise_precision_vs_a: float
    artifact_bytes: int
    predict_seconds: float
    n_clusters_emergent: int
    noise_fraction: float
    dbcv: float | None


def _load_embeds(path: Path, max_rows: int | None, seed: int) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if "embed" not in df.columns or "entity" not in df.columns:
        raise ValueError("parquet must contain embed and entity columns")
    df = df[df["entity"].astype(str) != NEGATIVE_LABEL].reset_index(drop=True)
    if max_rows is not None and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=seed).reset_index(drop=True)
    return df


def _sizeof_joblib(obj: object) -> int:
    buf = __import__("io").BytesIO()
    joblib.dump(obj, buf, compress=3)
    return int(buf.tell())


def _dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _manifold_artifact_bytes(transformer: EmbeddingTransformer) -> int:
    """PCA + clustering manifold size (ParametricUMAP via sidecar save, else joblib)."""
    pca_bytes = _sizeof_joblib(transformer.pca) if transformer.pca is not None else 0
    umap = transformer.umap
    if umap is None:
        return pca_bytes
    if is_parametric_umap(umap):
        with tempfile.TemporaryDirectory(prefix="pumap_size_") as tmp:
            out = Path(tmp) / "manifold"
            save_clustering_manifold(umap, out)
            return pca_bytes + _dir_bytes(out)
    return pca_bytes + _sizeof_joblib(umap)


def _split_idx(frame: pd.DataFrame, seed: int) -> tuple[np.ndarray, np.ndarray, str]:
    """Grouped 80/20 train/holdout split, the same primitive the in-fit measurement uses
    (:func:`~pelinker.linker.distillation.grouped_holdout_split`), so the two stay
    comparable."""
    split = grouped_holdout_split(frame, holdout_fraction=0.20, random_state=seed)
    return split.train_idx, split.holdout_idx, split.grouping


def _entity_agreement(
    pred_clusters: np.ndarray,
    pred_map: dict[int, str],
    ref_clusters: np.ndarray,
    ref_map: dict[int, str],
) -> float:
    """Agreement of mapped entity ids on rows where the reference is non-noise."""
    ref_ent = labels_to_entities(ref_clusters, ref_map, noise_label=NEGATIVE_LABEL)
    pred_ent = labels_to_entities(pred_clusters, pred_map, noise_label=NEGATIVE_LABEL)
    mask = ref_ent != NEGATIVE_LABEL
    if not np.any(mask):
        return float("nan")
    return float(np.mean(pred_ent[mask] == ref_ent[mask]))


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _noise_recall_precision(
    pred_labels: np.ndarray, ref_labels: np.ndarray
) -> tuple[float, float]:
    """Share of reference-noise rows called noise, and of called-noise rows that are."""
    ref_noise = ref_labels == -1
    pred_noise = pred_labels == -1
    recall = float(np.mean(pred_noise[ref_noise])) if ref_noise.any() else float("nan")
    precision = (
        float(np.mean(ref_noise[pred_noise])) if pred_noise.any() else float("nan")
    )
    return recall, precision


def _membership(clusterer: hdbscan.HDBSCAN, labels: np.ndarray) -> np.ndarray:
    """HDBSCAN's own membership for its fit rows, 0 on noise."""
    m = np.asarray(clusterer.probabilities_, dtype=np.float64).copy()
    m[labels == -1] = 0.0
    return np.clip(m, 0.0, 1.0)


def _fit_manifold(
    df: pd.DataFrame,
    *,
    manifold_kind: str,
    pca: int,
    umap_dim: int,
    mcs: int,
    seed: int,
    parametric_epochs: int,
) -> tuple[
    EmbeddingTransformer, hdbscan.HDBSCAN, np.ndarray, np.ndarray, float | None, float
]:
    tc = TransformConfig(
        pca_components=pca,
        umap_components=umap_dim,
        cluster_viz_components=min(3, umap_dim),
        cluster_viz_method="pca",
        manifold_kind=manifold_kind,  # type: ignore[arg-type]
        umap_seed=seed,
        pca_seed=seed,
        parametric_umap_n_training_epochs=parametric_epochs,
    )
    result = fit_manifold_clustering(
        df,
        transform_config=tc,
        min_cluster_size=mcs,
        prediction_data=True,
    )
    labels = np.asarray(result.cluster_labels, dtype=np.int64)
    noise = float(np.mean(labels == -1))
    dbcv = result.fit_metrics.dbcv
    return (
        result.transformer,
        result.clusterer,
        result.umap_clustering,
        labels,
        float(dbcv) if dbcv is not None and dbcv == dbcv else None,
        noise,
    )


def _predict_hdbscan(
    clusterer: hdbscan.HDBSCAN, X: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    lab, prob = approximate_predict(clusterer, X)
    return np.asarray(lab, dtype=np.int64), np.asarray(prob, dtype=np.float64).ravel()


def _emit_rate(labels: np.ndarray, scores: np.ndarray, thr: float) -> float:
    return float(np.mean((labels != -1) & (scores >= thr)))


def _arm_result(
    name: str,
    hold_pred: np.ndarray,
    hold_scores: np.ndarray,
    a_hold_labels: np.ndarray,
    a_hold_scores: np.ndarray,
    a_map: dict[int, str],
    pred_map: dict[int, str],
    *,
    emit_threshold: float,
    artifact_bytes: int,
    predict_seconds: float,
    n_clusters: int,
    noise_fraction: float,
    dbcv: float | None,
) -> ArmResult:
    mask = a_hold_labels != -1
    ari = (
        float(adjusted_rand_score(a_hold_labels[mask], hold_pred[mask]))
        if np.any(mask)
        else float("nan")
    )
    recall, precision = _noise_recall_precision(hold_pred, a_hold_labels)
    return ArmResult(
        name=name,
        agreement_vs_a=_entity_agreement(hold_pred, pred_map, a_hold_labels, a_map),
        ari_vs_a=ari,
        emit_rate=_emit_rate(hold_pred, hold_scores, emit_threshold),
        score_corr_vs_a=_corr(a_hold_scores, hold_scores),
        noise_recall_vs_a=recall,
        noise_precision_vs_a=precision,
        artifact_bytes=artifact_bytes,
        predict_seconds=predict_seconds,
        n_clusters_emergent=n_clusters,
        noise_fraction=noise_fraction,
        dbcv=dbcv,
    )


def _run_arm_head(
    name: str,
    X_all: np.ndarray,
    hold_idx: np.ndarray,
    a_hold_labels: np.ndarray,
    a_hold_scores: np.ndarray,
    a_map: dict[int, str],
    head: EntityHead,
    head_map: dict[int, str],
    n_clusters: int,
    noise_fraction: float,
    dbcv: float | None,
    artifact_bytes: int,
    emit_threshold: float,
) -> ArmResult:
    t0 = time.perf_counter()
    hold_pred, hold_scores = head.predict(X_all[hold_idx])
    dt = time.perf_counter() - t0
    return _arm_result(
        name,
        hold_pred,
        hold_scores,
        a_hold_labels,
        a_hold_scores,
        a_map,
        head_map,
        emit_threshold=emit_threshold,
        artifact_bytes=artifact_bytes,
        predict_seconds=dt,
        n_clusters=n_clusters,
        noise_fraction=noise_fraction,
        dbcv=dbcv,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings-parquet", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--min-cluster-size", type=int, default=20)
    parser.add_argument("--pca-components", type=int, default=50)
    parser.add_argument("--umap-dim", type=int, default=8)
    parser.add_argument("--max-rows", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--parametric-epochs", type=int, default=5)
    parser.add_argument("--mlp-hidden", type=int, nargs="+", default=[256, 128, 128])
    parser.add_argument(
        "--emit-threshold",
        type=float,
        default=0.3,
        help="thr_score every arm's emit rate is measured at",
    )
    args = parser.parse_args()

    report_dir = args.report_dir
    report_dir.mkdir(parents=True, exist_ok=True)

    df = _load_embeds(args.embeddings_parquet, args.max_rows, args.seed)
    entities = df["entity"].astype(str).to_numpy()
    train_idx, hold_idx, split_grouping = _split_idx(df, args.seed)
    thr = float(args.emit_threshold)
    print(
        f"split: {len(train_idx)} train / {len(hold_idx)} holdout "
        f"(grouped by {split_grouping})"
    )

    # Arm A: standard UMAP + HDBSCAN
    tx_a, cl_a, X_a, labels_a, dbcv_a, noise_a = _fit_manifold(
        df,
        manifold_kind="umap",
        pca=args.pca_components,
        umap_dim=args.umap_dim,
        mcs=args.min_cluster_size,
        seed=args.seed,
        parametric_epochs=args.parametric_epochs,
    )
    a_map = cluster_to_entity_map(entities[train_idx], labels_a[train_idx])
    # Every row is a fit row here, so A's exact labels pair with its own membership.
    member_a = _membership(cl_a, labels_a)
    a_hold_lab, a_hold_sc = labels_a[hold_idx], member_a[hold_idx]
    t0 = time.perf_counter()
    _predict_hdbscan(cl_a, X_a[hold_idx])
    a_pred_s = time.perf_counter() - t0
    a_emit = _emit_rate(a_hold_lab, a_hold_sc, thr)
    arm_a = ArmResult(
        name="A_legacy",
        agreement_vs_a=1.0,
        ari_vs_a=1.0,
        emit_rate=a_emit,
        score_corr_vs_a=1.0,
        noise_recall_vs_a=1.0,
        noise_precision_vs_a=1.0,
        artifact_bytes=_sizeof_joblib(cl_a) + _manifold_artifact_bytes(tx_a),
        predict_seconds=a_pred_s,
        n_clusters_emergent=int(len(set(int(x) for x in labels_a if x != -1))),
        noise_fraction=noise_a,
        dbcv=dbcv_a,
    )

    # Arm B/C/E: ParametricUMAP manifold
    tx_p, cl_p, X_p, labels_p, dbcv_p, noise_p = _fit_manifold(
        df,
        manifold_kind="parametric",
        pca=args.pca_components,
        umap_dim=args.umap_dim,
        mcs=args.min_cluster_size,
        seed=args.seed,
        parametric_epochs=args.parametric_epochs,
    )
    n_clusters_p = int(len(set(int(x) for x in labels_p if x != -1)))
    member_p = _membership(cl_p, labels_p)
    p_map = cluster_to_entity_map(entities[train_idx], labels_p[train_idx])
    manifold_p_bytes = _manifold_artifact_bytes(tx_p)

    # C: ParametricUMAP + HDBSCAN predict
    t0 = time.perf_counter()
    c_hold_lab, c_hold_sc = _predict_hdbscan(cl_p, X_p[hold_idx])
    c_pred_s = time.perf_counter() - t0
    arm_c = _arm_result(
        "C_iso_manifold",
        c_hold_lab,
        c_hold_sc,
        a_hold_lab,
        a_hold_sc,
        a_map,
        p_map,
        emit_threshold=thr,
        artifact_bytes=_sizeof_joblib(cl_p) + manifold_p_bytes,
        predict_seconds=c_pred_s,
        n_clusters=n_clusters_p,
        noise_fraction=noise_p,
        dbcv=dbcv_p,
    )

    hidden = tuple(int(h) for h in args.mlp_hidden)
    mlp_b = fit_mlp_entity_head(
        X_p[train_idx],
        labels_p[train_idx],
        member_p[train_idx],
        hidden_layer_sizes=hidden,
        random_state=args.seed,
    )
    arm_b = _run_arm_head(
        "B_compact",
        X_p,
        hold_idx,
        a_hold_lab,
        a_hold_sc,
        a_map,
        mlp_b,
        p_map,
        n_clusters_p,
        noise_p,
        dbcv_p,
        artifact_bytes=_sizeof_joblib(mlp_b) + manifold_p_bytes,
        emit_threshold=thr,
    )

    mlp_d = fit_mlp_entity_head(
        X_a[train_idx],
        labels_a[train_idx],
        member_a[train_idx],
        hidden_layer_sizes=hidden,
        random_state=args.seed,
    )
    manifold_a_bytes = _manifold_artifact_bytes(tx_a)
    arm_d = _run_arm_head(
        "D_iso_head",
        X_a,
        hold_idx,
        a_hold_lab,
        a_hold_sc,
        a_map,
        mlp_d,
        a_map,
        arm_a.n_clusters_emergent,
        noise_a,
        dbcv_a,
        artifact_bytes=_sizeof_joblib(mlp_d) + manifold_a_bytes,
        emit_threshold=thr,
    )

    lin_e = fit_linear_svc_entity_head(
        X_p[train_idx],
        labels_p[train_idx],
        member_p[train_idx],
        membership_hidden_layer_sizes=hidden,
        random_state=args.seed,
    )
    arm_e = _run_arm_head(
        "E_linear_control",
        X_p,
        hold_idx,
        a_hold_lab,
        a_hold_sc,
        a_map,
        lin_e,
        p_map,
        n_clusters_p,
        noise_p,
        dbcv_p,
        artifact_bytes=_sizeof_joblib(lin_e) + manifold_p_bytes,
        emit_threshold=thr,
    )

    arms = [arm_a, arm_b, arm_c, arm_d, arm_e]
    rows = [asdict(a) for a in arms]
    pd.DataFrame(rows).to_csv(report_dir / "arms.csv", index=False)

    # Gates relative to A, on D (the compact default): entity-id agreement on holdout.
    agree_ok = arm_d.agreement_vs_a >= 0.95
    emit_rel = abs(arm_d.emit_rate - arm_a.emit_rate) / max(arm_a.emit_rate, 1e-9)
    emit_ok = emit_rel <= 0.10
    size_ok = arm_d.artifact_bytes <= 15_000_000 or (
        arm_a.artifact_bytes / max(arm_d.artifact_bytes, 1) >= 5.0
    )
    latency_ok = arm_d.predict_seconds <= 1.5 * max(arm_a.predict_seconds, 1e-9)
    e_only = arm_e.agreement_vs_a >= 0.95 and arm_d.agreement_vs_a < 0.95
    passed = bool(agree_ok and emit_ok and size_ok and latency_ok and not e_only)

    summary: dict[str, Any] = {
        "n_rows": len(df),
        "min_cluster_size": args.min_cluster_size,
        "split": {
            "grouping": split_grouping,
            "n_train": int(len(train_idx)),
            "n_holdout": int(len(hold_idx)),
        },
        "emit_threshold": thr,
        "gates": {
            "agreement_vs_a_ge_0.95": agree_ok,
            "emit_rate_within_10pct": emit_ok,
            "size_ok": size_ok,
            "latency_le_1_5x": latency_ok,
            "linear_not_sole_passer": not e_only,
            "passed": passed,
        },
        # Reported, not gated: whether D abstains where A does and scores like A.
        "checks": {
            "noise_recall_vs_a": arm_d.noise_recall_vs_a,
            "noise_precision_vs_a": arm_d.noise_precision_vs_a,
            "score_corr_vs_a": arm_d.score_corr_vs_a,
        },
        "gated_arm": arm_d.name,
        "arm_d": asdict(arm_d),
        "arm_a": asdict(arm_a),
        "arm_b": asdict(arm_b),
        "arm_e": asdict(arm_e),
        "component_bytes": {
            "A_legacy_total": arm_a.artifact_bytes,
            "D_compact_total": arm_d.artifact_bytes,
            "D_head_only": _sizeof_joblib(mlp_d),
            "D_manifold": manifold_a_bytes,
        },
    }
    (report_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    verdict = "PASS" if passed else "FAIL"
    print(f"compact_predict_study: {verdict}")
    print(
        json.dumps({"gates": summary["gates"], "checks": summary["checks"]}, indent=2)
    )
    print(f"wrote {report_dir / 'arms.csv'} and {report_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
