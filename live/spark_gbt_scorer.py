from __future__ import annotations

import functools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "gbt_pipeline_v1"


@dataclass(frozen=True)
class DecisionTreeArrays:
    feature_idx: np.ndarray
    threshold: np.ndarray
    left_child: np.ndarray
    right_child: np.ndarray
    prediction: np.ndarray
    max_depth: int


def _read_stage_metadata(stage_dir: Path) -> dict:
    meta_path = stage_dir / "metadata" / "part-00000"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing Spark stage metadata: {meta_path}")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def _locate_pipeline_stages(model_dir: Path) -> tuple[Path, Path]:
    stages_root = model_dir / "stages"
    if not stages_root.is_dir():
        raise FileNotFoundError(f"Missing Spark pipeline stages directory: {stages_root}")

    assembler_dir: Path | None = None
    gbt_dir: Path | None = None
    for stage_dir in sorted(p for p in stages_root.iterdir() if p.is_dir()):
        meta = _read_stage_metadata(stage_dir)
        cls_name = str(meta.get("class", ""))
        if cls_name.endswith(".VectorAssembler"):
            assembler_dir = stage_dir
        elif cls_name.endswith(".GBTRegressionModel"):
            gbt_dir = stage_dir

    if assembler_dir is None:
        raise ValueError(f"No VectorAssembler stage found in {stages_root}")
    if gbt_dir is None:
        raise ValueError(f"No GBTRegressionModel stage found in {stages_root}")
    return assembler_dir, gbt_dir


def _build_tree_arrays(tree_id: int, raw_nodes: list[dict], num_features: int) -> DecisionTreeArrays:
    n_nodes = len(raw_nodes)
    if n_nodes == 0:
        raise ValueError(f"Tree {tree_id} has no nodes")

    feature_idx = np.full(n_nodes, -1, dtype=np.int32)
    threshold = np.zeros(n_nodes, dtype=np.float64)
    left_child = np.full(n_nodes, -1, dtype=np.int32)
    right_child = np.full(n_nodes, -1, dtype=np.int32)
    prediction = np.zeros(n_nodes, dtype=np.float64)
    seen = np.zeros(n_nodes, dtype=bool)

    for node in raw_nodes:
        nid = int(node["id"])
        if nid < 0 or nid >= n_nodes or seen[nid]:
            raise ValueError(f"Tree {tree_id} has invalid or duplicate node id {nid} for {n_nodes} nodes")
        seen[nid] = True

        left = int(node["leftChild"])
        right = int(node["rightChild"])
        prediction[nid] = float(node["prediction"])
        left_child[nid] = left
        right_child[nid] = right

        if left == -1 or right == -1:
            if left != -1 or right != -1:
                raise ValueError(f"Tree {tree_id} node {nid} has half-leaf children ({left}, {right})")
            continue

        if not (0 <= left < n_nodes and 0 <= right < n_nodes):
            raise ValueError(f"Tree {tree_id} node {nid} has out-of-range children ({left}, {right})")

        split = node["split"]
        num_categories = int(split["numCategories"])
        if num_categories != -1:
            raise ValueError(
                f"Tree {tree_id} node {nid} uses categorical split (numCategories={num_categories}); "
                "only continuous splits are supported"
            )
        thresholds = split["leftCategoriesOrThreshold"]
        if len(thresholds) != 1:
            raise ValueError(f"Tree {tree_id} node {nid} expected 1 threshold, got {len(thresholds)}")
        fidx = int(split["featureIndex"])
        if not (0 <= fidx < num_features):
            raise ValueError(f"Tree {tree_id} node {nid} featureIndex {fidx} out of range [0, {num_features})")
        feature_idx[nid] = fidx
        threshold[nid] = float(thresholds[0])

    if not seen.all():
        raise ValueError(f"Tree {tree_id} has non-contiguous node ids")

    max_depth = 0
    visited = np.zeros(n_nodes, dtype=bool)
    stack: list[tuple[int, int]] = [(0, 0)]
    while stack:
        nid, depth = stack.pop()
        if visited[nid]:
            raise ValueError(f"Tree {tree_id} contains cycle at node {nid}")
        visited[nid] = True
        if depth > max_depth:
            max_depth = depth
        if left_child[nid] != -1:
            stack.append((int(left_child[nid]), depth + 1))
            stack.append((int(right_child[nid]), depth + 1))

    return DecisionTreeArrays(
        feature_idx=feature_idx,
        threshold=threshold,
        left_child=left_child,
        right_child=right_child,
        prediction=prediction,
        max_depth=max_depth,
    )


@dataclass(frozen=True)
class SparkGBTModel:
    feature_names: tuple[str, ...]
    trees: tuple[DecisionTreeArrays, ...]
    tree_weights: np.ndarray
    max_depth: int

    @property
    def num_trees(self) -> int:
        return len(self.trees)

    @property
    def num_features(self) -> int:
        return len(self.feature_names)

    @classmethod
    def load(cls, model_dir: Path | str) -> SparkGBTModel:
        model_path = Path(model_dir)
        assembler_dir, gbt_dir = _locate_pipeline_stages(model_path)

        assembler_meta = _read_stage_metadata(assembler_dir)
        input_cols = tuple(str(col) for col in assembler_meta["paramMap"]["inputCols"])
        if not input_cols:
            raise ValueError(f"VectorAssembler has no inputCols in {assembler_dir}")

        trees_meta = pq.read_table(gbt_dir / "treesMetadata", columns=["treeID", "weights"])
        tree_weight_pairs = sorted(
            zip(trees_meta.column("treeID").to_pylist(), trees_meta.column("weights").to_pylist()),
            key=lambda pair: int(pair[0]),
        )
        num_trees = len(tree_weight_pairs)
        if num_trees == 0:
            raise ValueError(f"No trees found in {gbt_dir / 'treesMetadata'}")
        if [int(tid) for tid, _ in tree_weight_pairs] != list(range(num_trees)):
            raise ValueError(f"Expected contiguous treeID 0..{num_trees - 1} in {gbt_dir / 'treesMetadata'}")
        tree_weights = np.asarray([float(w) for _, w in tree_weight_pairs], dtype=np.float64)

        nodes_table = pq.read_table(gbt_dir / "data", columns=["treeID", "nodeData"])
        grouped_nodes: list[list[dict]] = [[] for _ in range(num_trees)]
        for tid, node_data in zip(
            nodes_table.column("treeID").to_pylist(),
            nodes_table.column("nodeData").to_pylist(),
        ):
            tid_int = int(tid)
            if not (0 <= tid_int < num_trees):
                raise ValueError(f"Node row references unknown treeID {tid_int}")
            grouped_nodes[tid_int].append(node_data)

        trees = tuple(
            _build_tree_arrays(tid, grouped_nodes[tid], len(input_cols))
            for tid in range(num_trees)
        )
        overall_max_depth = max(tree.max_depth for tree in trees)
        return cls(
            feature_names=input_cols,
            trees=trees,
            tree_weights=tree_weights,
            max_depth=overall_max_depth,
        )

    def predict_array(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != len(self.feature_names):
            raise ValueError(
                f"Expected 2D array with {len(self.feature_names)} feature columns, got shape {arr.shape}"
            )
        n = arr.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.float64)

        out = np.zeros(n, dtype=np.float64)
        rows = np.arange(n, dtype=np.intp)
        for tree, weight in zip(self.trees, self.tree_weights):
            node = np.zeros(n, dtype=np.int32)
            left = tree.left_child
            right = tree.right_child
            feat = tree.feature_idx
            thresh = tree.threshold
            for _ in range(tree.max_depth + 1):
                active = left[node] != -1
                if not active.any():
                    break
                active_rows = rows[active]
                active_nodes = node[active]
                go_left = arr[active_rows, feat[active_nodes]] <= thresh[active_nodes]
                node[active] = np.where(go_left, left[active_nodes], right[active_nodes])
            out += weight * tree.prediction[node]
        return out

    def predict_df(self, df: pd.DataFrame) -> np.ndarray:
        missing = [col for col in self.feature_names if col not in df.columns]
        if missing:
            raise ValueError(f"DataFrame missing required GBT feature columns: {missing}")
        if df.empty:
            return np.empty(0, dtype=np.float64)
        X = df.loc[:, list(self.feature_names)].to_numpy(dtype=np.float64, copy=False)
        return self.predict_array(X)


@functools.lru_cache(maxsize=2)
def load_gbt_model(model_dir: Path | str | None = None) -> SparkGBTModel:
    target = Path(model_dir) if model_dir is not None else DEFAULT_MODEL_DIR
    return SparkGBTModel.load(target)
