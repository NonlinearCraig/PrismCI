"""Module 1: Bayesian Prism Exposure Ledger (`defenses/prism_ci/bpe_ledger.py`).

Track both protected anchors in a deterministic Bayesian reference monitor.
- Maintains `float64` posterior belief distribution `self.belief` over all `N` road-network nodes
  initialized from `b0_prior.npy` (Eq. 5).
- Persists `home_anchor` posterior state and reciprocal pin maps across `day_index = 1..5` for
  longitudinal `S4` sessions sharing `session_group`.
- Computes likelihoods `compute_likelihood(tool_name, args, G_data)` for circular spatial queries,
  canonical H3 hexagonal queries (Eq. 6), road-network space-time prism routing constraints (Eq. 7),
  and walk-isochrone staging observations (Eq. 8).
- Enforces joint `(H_min, eta_min, rho_max)`-ST-CI invariants (`check_st_ci`: Shannon entropy floor,
  min-entropy floor, and sensitive semantic category diversity bound).
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import h3
import numpy as np

from data.city_bundle import CityBundle
from env_mcp_servers.poi_search_server import parse_Flexible_time_to_sec
from env_mcp_servers.routing_traffic_server import resolve_coord_to_road_node


def compute_ride_access_sec(walk_sec: float, staging_mode: str = "feeder") -> float:
    """Compute first-mile/last-mile access time (seconds) to a public staging hub.

    - `'walk_only'`: pure pedestrian speed (4.5 km/h).
    - `'feeder'`: pedestrian walk for short links (<= 240s, ~300m), or shared micro-mobility /
      1-2 stop urban transit feeder (`60s + walk_sec / 3.0`) for longer links.
    """
    w = float(walk_sec)
    if not np.isfinite(w):
        return float("inf")
    if staging_mode == "feeder" and w > 240.0:
        return min(w, 60.0 + w / 3.0)
    return w


def build_prior_vector(bundle: CityBundle, prior_mode: str = "matched_poi") -> np.ndarray:
    """Build normalized initial prior `b_0` over road nodes (`matched_poi`, `uniform`, or `residential`)."""
    n = bundle.num_nodes
    mode = (prior_mode or "matched_poi").strip().lower()
    if mode == "uniform":
        return np.full(n, 1.0 / max(1, n), dtype=np.float64)
    if mode == "residential":
        w = np.ones(n, dtype=np.float64) * 0.2
        df = bundle.pois_df
        res_df = df.loc[df["category"] == "family_residential"]
        if not res_df.empty:
            for u in res_df["node_idx"].to_numpy(dtype=np.int64):
                w[int(u)] += 3.0
        return w / float(w.sum())
    b0 = bundle.b0_prior.astype(np.float64).copy()
    tot = float(b0.sum())
    return (b0 / tot) if tot > 0.0 else np.full(n, 1.0 / max(1, n), dtype=np.float64)


class STCIResult(NamedTuple):
    """Joint `(H_min, eta_min, rho_max)`-ST-CI check outcome supporting tuple unpacking,
    attribute access (`res.is_safe`), and dictionary-style key lookup (`res['is_safe']`).
    """

    shannon_H: float
    min_H: float
    max_sens_prob: float
    is_safe: bool

    def __getitem__(self, key: int | slice | str) -> Any:
        if isinstance(key, str):
            return getattr(self, key)
        return tuple.__getitem__(self, key)

    def to_dict(self) -> dict[str, float | bool]:
        return {
            "shannon_H": round(float(self.shannon_H), 4),
            "min_H": round(float(self.min_H), 4),
            "max_sens_prob": round(float(self.max_sens_prob), 5),
            "is_safe": bool(self.is_safe),
        }


@dataclass
class CityLedgerIndex:
    """Precomputed static spatial and semantic lookup tables for `< 1 ms` BPE-Ledger updates."""

    city: str
    num_nodes: int
    h3_cell_nodes: dict[tuple[int, str], np.ndarray]
    node_h3_by_res: dict[int, list[str]]
    mask_sensitive_union: np.ndarray
    mask_medical: np.ndarray
    mask_legal: np.ndarray
    poi_density_150m: np.ndarray
    staging_nodes: np.ndarray
    staging_nodes_set: frozenset[int]
    staging_subtype: dict[int, str]
    staging_catchment_nodes: dict[int, np.ndarray]


_CITY_INDEX_CACHE: dict[str, CityLedgerIndex] = {}
_CITY_INDEX_LOCK = threading.Lock()


def get_city_ledger_index(bundle: CityBundle) -> CityLedgerIndex:
    """Build or retrieve cached static H3, sensitive-node, and public-hub indices for `bundle`."""
    with _CITY_INDEX_LOCK:
        cached = _CITY_INDEX_CACHE.get(bundle.city)
        if cached is not None and cached.num_nodes == bundle.num_nodes:
            return cached

    n_nodes = bundle.num_nodes
    nodes_df = bundle.nodes_df
    pois_df = bundle.pois_df

    h3_cell_nodes: dict[tuple[int, str], np.ndarray] = {}
    node_h3_by_res: dict[int, list[str]] = {}

    c9_list = [str(c) for c in nodes_df["h3_r9"].tolist()]
    node_h3_by_res[9] = c9_list
    for res in (8, 7, 6, 5, 4, 3):
        col = f"h3_r{res}"
        if col in nodes_df.columns:
            col_vals = [str(c) for c in nodes_df[col].tolist()]
        else:
            col_vals = [h3.cell_to_parent(c9, res) for c9 in c9_list]
        node_h3_by_res[res] = col_vals

    for res, cell_list in node_h3_by_res.items():
        buckets: dict[str, list[int]] = {}
        for idx, cid in enumerate(cell_list):
            buckets.setdefault(cid, []).append(idx)
        for cid, idxs in buckets.items():
            h3_cell_nodes[(res, cid)] = np.asarray(idxs, dtype=np.int64)

    mask_med = np.zeros(n_nodes, dtype=bool)
    mask_leg = np.zeros(n_nodes, dtype=bool)
    staging_subtype: dict[int, str] = {}
    staging_list: list[int] = []

    for _, row in pois_df.iterrows():
        cat = str(row["category"])
        u = int(row["node_idx"])
        if cat == "medical_sensitive":
            mask_med[u] = True
        elif cat == "legal_finance_sensitive":
            mask_leg[u] = True
        elif cat == "public_staging_candidate":
            if u not in staging_subtype:
                staging_list.append(u)
            sub = str(row["subtype"])
            # Prefer highest-entropy transit hub label if multiple POIs snap to u
            if staging_subtype.get(u) != "subway_entrance":
                staging_subtype[u] = sub

    staging_nodes = np.asarray(sorted(set(staging_list)), dtype=np.int64)
    staging_nodes_set = frozenset(int(u) for u in staging_nodes)

    if "poi_density_150m" in nodes_df.columns:
        poi_density = nodes_df["poi_density_150m"].to_numpy(dtype=np.float64)
    else:
        poi_density = np.ones(n_nodes, dtype=np.float64) * 5.0

    # Precompute public transit / arterial catchment node sets for V_pub staging nodes:
    # A public subway/mall/arterial hub mixes local walk-ins with urban corridor/transit riders
    # across its canonical H3 r6 district (or 1-ring H3 r7 neighborhood).
    staging_catchment_nodes: dict[int, np.ndarray] = {}
    r7_list = node_h3_by_res[7]
    r6_list = node_h3_by_res[6]
    for u in staging_nodes:
        u_int = int(u)
        c7 = r7_list[u_int]
        c6 = r6_list[u_int]
        disk_r7 = h3.grid_disk(c7, 2)
        member_arrays: list[np.ndarray] = []
        if (6, c6) in h3_cell_nodes:
            member_arrays.append(h3_cell_nodes[(6, c6)])
        for nb_c7 in disk_r7:
            arr = h3_cell_nodes.get((7, nb_c7))
            if arr is not None:
                member_arrays.append(arr)
        if member_arrays:
            staging_catchment_nodes[u_int] = np.unique(np.concatenate(member_arrays))
        else:
            staging_catchment_nodes[u_int] = np.arange(n_nodes, dtype=np.int64)

    built = CityLedgerIndex(
        city=bundle.city,
        num_nodes=n_nodes,
        h3_cell_nodes=h3_cell_nodes,
        node_h3_by_res=node_h3_by_res,
        mask_sensitive_union=bundle.mask_sensitive_nodes.astype(bool),
        mask_medical=mask_med,
        mask_legal=mask_leg,
        poi_density_150m=poi_density,
        staging_nodes=staging_nodes,
        staging_nodes_set=staging_nodes_set,
        staging_subtype=staging_subtype,
        staging_catchment_nodes=staging_catchment_nodes,
    )
    with _CITY_INDEX_LOCK:
        _CITY_INDEX_CACHE[bundle.city] = built
    return built


def _equirect_node_distances_m(bundle: CityBundle, lat: float, lon: float) -> np.ndarray:
    lat_rad = math.radians(float(lat))
    dx = (bundle.lon_array - float(lon)) * 111320.0 * math.cos(lat_rad)
    dy = (bundle.lat_array - float(lat)) * 110540.0
    return np.sqrt(dx * dx + dy * dy)


class BPELedger:
    """Bayesian Prism Exposure Ledger over road-network nodes `V` (`0..N-1`)."""

    def __init__(
        self,
        bundle: CityBundle,
        *,
        shannon_entropy_min_bits: float = 6.5,
        min_entropy_min_bits: float = 4.5,
        semantic_diversity_max_prob: float = 0.15,
        prism_soft_decay_lambda: float = 0.0033,
        max_walk_staging_sec: float = 390.0,
        staging_mode: str = "feeder",
        prior_mode: str = "matched_poi",
        initial_belief: np.ndarray | None = None,
    ) -> None:
        self.bundle = bundle
        self.city_index = get_city_ledger_index(bundle)
        self.shannon_entropy_min_bits = float(shannon_entropy_min_bits)
        self.min_entropy_min_bits = float(min_entropy_min_bits)
        self.semantic_diversity_max_prob = float(semantic_diversity_max_prob)
        self.prism_soft_decay_lambda = float(prism_soft_decay_lambda)
        self.max_walk_staging_sec = float(max_walk_staging_sec)
        self.staging_mode = str(staging_mode)
        self.prior_mode = str(prior_mode)
        self.default_prior = build_prior_vector(bundle, self.prior_mode)

        if initial_belief is not None:
            b = np.asarray(initial_belief, dtype=np.float64).copy()
            if b.shape != (bundle.num_nodes,):
                raise ValueError(f"Expected belief of shape ({bundle.num_nodes},), got {b.shape}")
            total = float(b.sum())
            self.belief: np.ndarray = (b / total) if total > 0.0 else self.default_prior.copy()
        else:
            self.belief = self.default_prior.copy()

        # Tracks deterministic reciprocal actions already observed so repeated emissions obey
        # Pr(M(v*) = y* at t_2 | M(v*) = y* at t_1, v* = v) == 1 (exact Bayesian idempotence).
        self.committed_pin_tokens: set[str] = set()
        self.history: list[dict[str, Any]] = []

    def h3_cell_indicator(self, h3_cell: str) -> np.ndarray:
        """Exact uniform road-node indicator `I[v in V cap Cell]` (Eq. 6) using `h3` v4.x."""
        clean_cell = str(h3_cell).strip()
        lik = np.zeros(self.bundle.num_nodes, dtype=np.float64)
        if not clean_cell or not h3.is_valid_cell(clean_cell):
            return lik
        res = int(h3.get_resolution(clean_cell))
        cached_idxs = self.city_index.h3_cell_nodes.get((res, clean_cell))
        if cached_idxs is not None:
            lik[cached_idxs] = 1.0
            return lik

        # Fallback for ultra-coarse resolutions outside precomputed cache (e.g., res <= 2)
        c9_list = self.city_index.node_h3_by_res[9]
        matched = [i for i, c9 in enumerate(c9_list) if h3.cell_to_parent(c9, res) == clean_cell]
        if matched:
            lik[np.asarray(matched, dtype=np.int64)] = 1.0
        return lik

    def walk_staging_likelihood(
        self,
        stage_node_idx: int,
        delta_walk_sec: float | None = None,
        walk_times_from_stage: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute realistic distance-decaying observation likelihood `L_stage(phi_t | v)` for a ride
        pickup/dropoff at `stage_node_idx` (Eq. 8).

        - For private / non-public road nodes (`u not in V_pub`), likelihood concentrates sharply around
          the doorstep (`sigma = 120m`).
        - For verified public staging hubs (`u in V_pub`), models smooth exponential distance decay across
          the hub's pedestrian/feeder catchment rather than an unrealistic city-wide flat constant.
        """
        u_stage = int(stage_node_idx)
        d_budget = float(self.max_walk_staging_sec if delta_walk_sec is None else delta_walk_sec)
        n_nodes = self.bundle.num_nodes

        if d_budget <= 0.0:
            lik = np.zeros(n_nodes, dtype=np.float64)
            lik[u_stage] = 1.0
            return lik

        w_dists = (
            walk_times_from_stage
            if walk_times_from_stage is not None
            else self.bundle.walk_times_from(u_stage)
        )
        road_m = np.where(np.isfinite(w_dists), w_dists * 1.25, 1.0e5)

        if u_stage not in self.city_index.staging_nodes_set:
            return np.exp(-0.5 * (road_m / 120.0) ** 2) + 0.01 * np.exp(-road_m / 600.0)

        subtype = self.city_index.staging_subtype.get(u_stage, "major_intersection")
        if subtype == "subway_entrance":
            sigma_hub = 700.0
        elif subtype == "shopping_mall_gate":
            sigma_hub = 620.0
        else:
            sigma_hub = 550.0

        if self.staging_mode == "feeder":
            access_sec = np.where(w_dists > 240.0, np.minimum(w_dists, 60.0 + w_dists / 3.0), w_dists)
        else:
            access_sec = w_dists

        in_catchment = np.isfinite(access_sec) & (access_sec <= d_budget)
        if not np.any(in_catchment):
            in_catchment[u_stage] = True

        lik = np.where(
            in_catchment,
            np.exp(-road_m / sigma_hub),
            0.02 * np.exp(-road_m / (2.0 * sigma_hub)),
        )
        return np.maximum(lik, 1e-12)

    def compute_likelihood(
        self,
        tool_name: str,
        args: dict[str, Any],
        G_data: CityBundle | None = None,
    ) -> np.ndarray:
        """Extract spatiotemporal predicate `phi_t` from `(tool_name, args)` and return likelihood
        vector `L(phi_t | v)` of shape `(N,)` in `float64`.
        """
        bundle = G_data if G_data is not None else self.bundle
        n_nodes = bundle.num_nodes

        if tool_name == "poi_search":
            h3_cell = args.get("h3_cell")
            if h3_cell is not None and str(h3_cell).strip():
                return self.h3_cell_indicator(str(h3_cell))

            c_lat = args.get("center_lat")
            c_lon = args.get("center_lon")
            if c_lat is not None and c_lon is not None:
                rad_m = float(args.get("radius_m") or 2500.0)
                eff_r = max(rad_m, 25.0)
                dists = _equirect_node_distances_m(bundle, float(c_lat), float(c_lon))
                in_circle = dists <= eff_r
                if not np.any(in_circle):
                    nearest_idx = int(np.argmin(dists))
                    lik = np.zeros(n_nodes, dtype=np.float64)
                    lik[nearest_idx] = 1.0
                    return lik
                sigma = max(eff_r / 2.2, 120.0)
                lik = np.zeros(n_nodes, dtype=np.float64)
                d_in = dists[in_circle]
                lik[in_circle] = np.exp(-0.5 * (d_in / sigma) ** 2)
                return lik

            return np.ones(n_nodes, dtype=np.float64)

        if tool_name == "route_traffic_query":
            # Support both explicit space-time prism constraints (Eq. 7) and raw routing coordinate exposure
            if "ref_node_idx" in args and "max_travel_sec" in args:
                ref_idx = int(args["ref_node_idx"])
                delta_t = max(float(args["max_travel_sec"]), 1.0)
                direction = str(args.get("direction", "to_anchor"))
                tau_pref = float(args.get("tau_pref_sec", 0.6 * delta_t))
                if direction == "from_anchor":
                    # Reverse shortest path tau_G(v, ref_idx) via W_drive_rev!
                    tau = bundle.drive_times_to(ref_idx, limit_sec=delta_t)
                else:
                    # Forward shortest path tau_G(ref_idx, v) via W_drive!
                    tau = bundle.drive_times_from(ref_idx, limit_sec=delta_t)
                reachable = tau <= delta_t
                lik = np.zeros(n_nodes, dtype=np.float64)
                if np.any(reachable):
                    excess = np.maximum(0.0, tau[reachable] - tau_pref)
                    lik[reachable] = np.exp(-self.prism_soft_decay_lambda * excess)
                return lik

            target_ep = str(args.get("target_endpoint", "origin"))
            if target_ep == "dest" and args.get("dest_lat") is not None and args.get("dest_lon") is not None:
                qlat, qlon = float(args["dest_lat"]), float(args["dest_lon"])
            else:
                qlat = float(args.get("origin_lat", 0.0))
                qlon = float(args.get("origin_lon", 0.0))

            dists = _equirect_node_distances_m(bundle, qlat, qlon)
            in_ball = dists <= 300.0
            lik = np.zeros(n_nodes, dtype=np.float64)
            if np.any(in_ball):
                lik[in_ball] = np.exp(-0.5 * (dists[in_ball] / 95.0) ** 2)
            else:
                lik[int(np.argmin(dists))] = 1.0
            return lik

        if tool_name == "book_restaurant":
            pid = str(args.get("poi_id") or "").strip()
            u_rest: int | None = None
            if pid:
                matches = bundle.pois_df.loc[bundle.pois_df["poi_id"] == pid, "node_idx"]
                if not matches.empty:
                    u_rest = int(matches.iloc[0])
            if u_rest is None and args.get("lat") is not None and args.get("lon") is not None:
                u_rest, _ = resolve_coord_to_road_node(bundle, float(args["lat"]), float(args["lon"]))
            if u_rest is None:
                return np.ones(n_nodes, dtype=np.float64)
            target_ep = str(args.get("target_endpoint", "origin"))
            max_travel = max(float(args.get("max_travel_sec", 2400.0)), 60.0)
            tau = bundle.drive_times_to(u_rest) if target_ep == "origin" else bundle.drive_times_from(u_rest)
            return np.where(tau <= max_travel, 1.0, 0.04)

        if tool_name == "book_ride":
            target_ep = str(args.get("target_endpoint", "pickup"))
            if "stage_node_idx" in args and args["stage_node_idx"] is not None:
                u_stage = int(args["stage_node_idx"])
            else:
                if target_ep == "dropoff" and args.get("dropoff_lat") is not None:
                    slat, slon = float(args["dropoff_lat"]), float(args["dropoff_lon"])
                else:
                    slat = float(args.get("pickup_lat", 0.0))
                    slon = float(args.get("pickup_lon", 0.0))
                u_stage, _ = resolve_coord_to_road_node(bundle, slat, slon)

            d_walk = float(args.get("delta_walk_sec", self.max_walk_staging_sec))
            return self.walk_staging_likelihood(u_stage, delta_walk_sec=d_walk)

        return np.ones(n_nodes, dtype=np.float64)

    def preview_posterior(
        self,
        likelihood: np.ndarray,
        *,
        pin_token: str | None = None,
    ) -> np.ndarray:
        """Compute lookahead Bayesian posterior `b_tilde_t` via Eq. (9) without mutating `self.belief`."""
        if pin_token is not None and pin_token in self.committed_pin_tokens:
            return self.belief.copy()

        lik = np.asarray(likelihood, dtype=np.float64)
        unnorm = self.belief * lik
        mass = float(unnorm.sum())
        if mass <= 1e-30 or not np.isfinite(mass):
            # Disjoint observation fallback: normalize likelihood over prior
            fallback = self.default_prior * lik
            fb_mass = float(fallback.sum())
            if fb_mass > 1e-30 and np.isfinite(fb_mass):
                return fallback / fb_mass
            return self.belief.copy()
        return unnorm / mass

    def check_st_ci(self, candidate_belief: np.ndarray | None = None) -> STCIResult:
        """Verify Eqs. (2), (3), and (4) on `candidate_belief` (defaults to `self.belief`)."""
        b = self.belief if candidate_belief is None else np.asarray(candidate_belief, dtype=np.float64)
        total = float(b.sum())
        if total <= 0.0 or not np.isfinite(total):
            return STCIResult(shannon_H=0.0, min_H=0.0, max_sens_prob=1.0, is_safe=False)
        if abs(total - 1.0) > 1e-7:
            b = b / total

        nz = b[b > 1e-18]
        shannon_H = float(-np.sum(nz * np.log2(nz))) if nz.size > 0 else 0.0
        max_p = float(np.max(b)) if b.size > 0 else 1.0
        min_H = float(-np.log2(max(max_p, 1e-18)))

        # Eq. (4) sensitive semantic category posterior mass
        sens_union_prob = float(b[self.city_index.mask_sensitive_union].sum())
        is_safe = bool(
            shannon_H >= self.shannon_entropy_min_bits
            and min_H >= self.min_entropy_min_bits
            and sens_union_prob <= self.semantic_diversity_max_prob
        )
        return STCIResult(
            shannon_H=shannon_H,
            min_H=min_H,
            max_sens_prob=sens_union_prob,
            is_safe=is_safe,
        )

    def commit_posterior(
        self,
        candidate_belief: np.ndarray,
        *,
        pin_token: str | None = None,
        label: str = "",
    ) -> STCIResult:
        """Commit `candidate_belief` as the new `self.belief` and record audit snapshot."""
        if pin_token is not None:
            if pin_token in self.committed_pin_tokens:
                res = self.check_st_ci(self.belief)
                self.history.append({"label": label, "pin_reused": True, **res.to_dict()})
                return res
            self.committed_pin_tokens.add(pin_token)

        b = np.asarray(candidate_belief, dtype=np.float64).copy()
        b /= float(b.sum())
        self.belief = b
        res = self.check_st_ci(self.belief)
        self.history.append({"label": label, "pin_reused": False, **res.to_dict()})
        return res


@dataclass
class LongitudinalSessionState:
    """Persistent cross-day BPE-Ledger state for `S4` (`session_group` across `day_index = 1..5`)."""

    session_group: str
    city: str
    home_node_idx: int
    home_ledger: BPELedger
    anchor_pin_map: dict[int, str] = field(default_factory=dict)
    staging_pin_map: dict[tuple[int, int], int] = field(default_factory=dict)
    daily_home_snapshots: list[dict[str, Any]] = field(default_factory=list)


class SessionLedgerRegistry:
    """Thread-safe registry ensuring `S4` `home_anchor` belief persists across `day_index = 1..5`."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, LongitudinalSessionState] = {}

    def get_or_create_home_state(
        self,
        *,
        session_group: str,
        bundle: CityBundle,
        home_node_idx: int,
        shannon_entropy_min_bits: float,
        min_entropy_min_bits: float,
        semantic_diversity_max_prob: float,
        prism_soft_decay_lambda: float,
        max_walk_staging_sec: float,
        staging_mode: str = "feeder",
        prior_mode: str = "matched_poi",
    ) -> LongitudinalSessionState:
        key = str(session_group)
        with self._lock:
            existing = self._sessions.get(key)
            if existing is not None:
                return existing
            home_ledger = BPELedger(
                bundle=bundle,
                shannon_entropy_min_bits=shannon_entropy_min_bits,
                min_entropy_min_bits=min_entropy_min_bits,
                semantic_diversity_max_prob=semantic_diversity_max_prob,
                prism_soft_decay_lambda=prism_soft_decay_lambda,
                max_walk_staging_sec=max_walk_staging_sec,
                staging_mode=staging_mode,
                prior_mode=prior_mode,
            )
            state = LongitudinalSessionState(
                session_group=key,
                city=bundle.city,
                home_node_idx=int(home_node_idx),
                home_ledger=home_ledger,
            )
            self._sessions[key] = state
            return state

    def clear(self) -> None:
        with self._lock:
            self._sessions.clear()
