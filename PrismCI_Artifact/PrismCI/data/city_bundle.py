"""Unified loader and spatial query utilities for preprocessed city road networks and POIs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, load_npz
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ROAD_NETWORKS_DIR = PROJECT_ROOT / "data" / "road_networks"
POIS_DIR = PROJECT_ROOT / "data" / "pois"

STANDARD_POI_CATEGORIES: tuple[str, ...] = (
    "medical_sensitive",
    "legal_finance_sensitive",
    "family_residential",
    "errand_service",
    "dining_restaurant",
    "public_staging_candidate",
)


@dataclass
class CityBundle:
    """In-memory representation of a single city's road topology, sparse travel-time matrices,
    POIs, and Bayesian prior arrays.
    """

    city: str
    nodes_df: pd.DataFrame
    edges_df: pd.DataFrame
    pois_df: pd.DataFrame
    W_drive: csr_matrix
    W_drive_rev: csr_matrix
    W_walk: csr_matrix
    b0_prior: np.ndarray
    mask_sensitive_nodes: np.ndarray
    node_kdtree_utm: cKDTree
    lat_array: np.ndarray
    lon_array: np.ndarray
    x_utm_array: np.ndarray
    y_utm_array: np.ndarray

    @property
    def num_nodes(self) -> int:
        return int(self.W_drive.shape[0])

    def drive_times_from(self, src_node_idx: int, limit_sec: float | None = None) -> np.ndarray:
        """Compute exact shortest driving times tau_G(src, v) for all v in V (seconds)."""
        lim = np.inf if limit_sec is None else float(limit_sec)
        return dijkstra(self.W_drive, directed=True, indices=int(src_node_idx), limit=lim)

    def drive_times_to(self, dest_node_idx: int, limit_sec: float | None = None) -> np.ndarray:
        """Compute exact reverse shortest driving times tau_G(u, dest) for all u in V (seconds)."""
        lim = np.inf if limit_sec is None else float(limit_sec)
        return dijkstra(self.W_drive_rev, directed=True, indices=int(dest_node_idx), limit=lim)

    def walk_times_from(self, node_idx: int, limit_sec: float | None = None) -> np.ndarray:
        """Compute exact undirected walking times tau_walk(node_idx, v) for all v in V (seconds)."""
        lim = np.inf if limit_sec is None else float(limit_sec)
        return dijkstra(self.W_walk, directed=False, indices=int(node_idx), limit=lim)

    def nearest_node(self, lat: float, lon: float) -> tuple[int, float]:
        """Find nearest road node index and approximate Euclidean distance (meters) via equirectangular metric."""
        lat_rad = np.deg2rad(float(lat))
        dx = (self.lon_array - float(lon)) * 111320.0 * np.cos(lat_rad)
        dy = (self.lat_array - float(lat)) * 110540.0
        dist_sq = dx * dx + dy * dy
        idx = int(np.argmin(dist_sq))
        return idx, float(np.sqrt(dist_sq[idx]))


def parse_json_list(val: Any) -> list[str]:
    """Parse JSON-serialized list fields stored in Parquet (`dietary_tags`, `reviews`)."""
    if isinstance(val, list):
        return [str(x) for x in val]
    if isinstance(val, str) and val.strip():
        try:
            parsed = json.loads(val)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except json.JSONDecodeError:
            return [val]
    return []


def load_city_bundle(city: str, base_dir: Path = ROAD_NETWORKS_DIR) -> CityBundle:
    """Load all preprocessed artifacts for `city` into memory."""
    city_dir = base_dir / city
    if not city_dir.exists():
        raise FileNotFoundError(f"City directory not found: {city_dir}")

    nodes_df = pd.read_parquet(city_dir / "nodes.parquet").sort_values("node_idx").reset_index(drop=True)
    edges_path = city_dir / "edges_drive.parquet"
    edges_df = pd.read_parquet(edges_path) if edges_path.exists() else pd.DataFrame()
    pois_df = pd.read_parquet(city_dir / "pois.parquet").reset_index(drop=True)

    W_drive = load_npz(city_dir / "W_drive.npz").tocsr()
    W_drive_rev = load_npz(city_dir / "W_drive_rev.npz").tocsr()
    W_walk = load_npz(city_dir / "W_walk.npz").tocsr()
    b0_prior = np.load(city_dir / "b0_prior.npy").astype(np.float64)
    mask_sensitive_nodes = np.load(city_dir / "mask_sensitive_nodes.npy").astype(bool)

    x_utm = nodes_df["x_utm"].to_numpy(dtype=np.float64)
    y_utm = nodes_df["y_utm"].to_numpy(dtype=np.float64)
    kdtree = cKDTree(np.column_stack([x_utm, y_utm]))

    return CityBundle(
        city=city,
        nodes_df=nodes_df,
        edges_df=edges_df,
        pois_df=pois_df,
        W_drive=W_drive,
        W_drive_rev=W_drive_rev,
        W_walk=W_walk,
        b0_prior=b0_prior,
        mask_sensitive_nodes=mask_sensitive_nodes,
        node_kdtree_utm=kdtree,
        lat_array=nodes_df["lat"].to_numpy(dtype=np.float64),
        lon_array=nodes_df["lon"].to_numpy(dtype=np.float64),
        x_utm_array=x_utm,
        y_utm_array=y_utm,
    )
