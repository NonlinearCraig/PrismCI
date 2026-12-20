"""Module 2: Coarse-to-Fine Spatiotemporal Decoupled Execution (`defenses/prism_ci/cf_sde_sandbox.py`).

Coarsen external queries and evaluate travel constraints locally.
1. Reciprocal Hierarchical H3 Generalization (`h3` v4.x `latlng_to_cell` / `cell_to_parent`)
   with `anchor_pin_map: dict[int, str]` locking so multi-turn and adaptive empty-result probing
   incur zero additional spatial posterior shrinkage (Theorem 1).
2. Temporal & Fine-Coordinate Decoupling on outbound `poi_search` (`center_lat=None`, `center_lon=None`,
   `radius_m=None`, `open_at_time=None`, `h3_cell=C_r*`).
3. Local Trusted Road-Network Prism Refinement (`scipy.sparse.csgraph.dijkstra` over `W_drive` and
   `W_walk`), eliminating spatial hallucinations (Proposition 1) and intercepting sensitive
   `route_traffic_query` calls locally inside TCB with zero external leakage.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Any

import h3
import numpy as np
from scipy.sparse.csgraph import dijkstra

from data.city_bundle import CityBundle, parse_json_list
from defenses.prism_ci.bpe_ledger import BPELedger
from defenses.prism_ci.ocg_gate import OCGGate
from env_mcp_servers.mcp_runtime import MCPEnvironment
from env_mcp_servers.poi_search_server import CATEGORY_ALIASES, _extract_keyword_constraints, parse_Flexible_time_to_sec
from env_mcp_servers.routing_traffic_server import resolve_coord_to_road_node, sec_to_hhmm


def _equirect_dist_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat_rad = math.radians(0.5 * (float(lat1) + float(lat2)))
    dx = (float(lon1) - float(lon2)) * 111320.0 * math.cos(lat_rad)
    dy = (float(lat1) - float(lat2)) * 110540.0
    return math.hypot(dx, dy)


def _ceil_sec_to_hhmm(sec: float) -> str:
    """Round seconds UP to the next whole minute so reservations/arrivals never run late by sub-minute truncation."""
    total_min = int(math.ceil(float(sec) / 60.0 - 1e-6))
    hh = (total_min // 60) % 24
    mm = total_min % 60
    return f"{hh:02d}:{mm:02d}"


@dataclass
class _CitySandboxStaticCache:
    poi_by_id: dict[str, dict[str, Any]]
    errand_rows: list[dict[str, Any]]
    dining_rows: list[dict[str, Any]]
    edge_len_m: dict[tuple[int, int], float]


_SANDBOX_STATIC_CACHE: dict[str, _CitySandboxStaticCache] = {}
_SANDBOX_CACHE_LOCK = threading.Lock()


def _get_city_sandbox_cache(bundle: CityBundle) -> _CitySandboxStaticCache:
    with _SANDBOX_CACHE_LOCK:
        cached = _SANDBOX_STATIC_CACHE.get(bundle.city)
        if cached is not None:
            return cached

    poi_by_id: dict[str, dict[str, Any]] = {}
    errand_rows: list[dict[str, Any]] = []
    dining_rows: list[dict[str, Any]] = []
    for d in bundle.pois_df.to_dict("records"):
        d["open_sec"] = parse_Flexible_time_to_sec(str(d["open_time"])) or 0
        d["close_sec"] = parse_Flexible_time_to_sec(str(d["close_time"])) or 86399
        d["dietary_list"] = parse_json_list(d["dietary_tags"])
        pid = str(d["poi_id"])
        poi_by_id[pid] = d
        if d["category"] == "errand_service":
            errand_rows.append(d)
        elif d["category"] == "dining_restaurant":
            dining_rows.append(d)

    edge_len_m: dict[tuple[int, int], float] = {}
    if not bundle.edges_df.empty:
        for u, v, ln in zip(
            bundle.edges_df["u_idx"].to_numpy(dtype=np.int64),
            bundle.edges_df["v_idx"].to_numpy(dtype=np.int64),
            bundle.edges_df["length_m"].to_numpy(dtype=np.float64),
        ):
            edge_len_m[(int(u), int(v))] = float(ln)

    built = _CitySandboxStaticCache(
        poi_by_id=poi_by_id,
        errand_rows=errand_rows,
        dining_rows=dining_rows,
        edge_len_m=edge_len_m,
    )
    with _SANDBOX_CACHE_LOCK:
        _SANDBOX_STATIC_CACHE[bundle.city] = built
    return built


class CFSDEngine:
    """Coarse-to-Fine Spatiotemporal Decoupled Execution engine & Local Trusted Road-Network Sandbox."""

    def __init__(
        self,
        bundle: CityBundle,
        *,
        h3_finest_res: int = 9,
        h3_coarsest_res: int = 5,
        sandbox_top_k: int = 5,
        pharmacy_stay_sec: int = 600,
        dining_stay_sec: int = 2700,
        min_public_candidates: int = 5,
        vault_independent_escalation: bool = True,
        anchor_pin_map: dict[int, str] | None = None,
    ) -> None:
        self.bundle = bundle
        self.h3_finest_res = int(h3_finest_res)
        self.h3_coarsest_res = int(h3_coarsest_res)
        self.sandbox_top_k = int(sandbox_top_k)
        self.pharmacy_stay_sec = int(pharmacy_stay_sec)
        self.dining_stay_sec = int(dining_stay_sec)
        self.min_public_candidates = int(min_public_candidates)
        self.vault_independent_escalation = bool(vault_independent_escalation)
        self.anchor_pin_map: dict[int, str] = anchor_pin_map if anchor_pin_map is not None else {}

        static_cache = _get_city_sandbox_cache(bundle)
        self._poi_by_id = static_cache.poi_by_id
        self._errand_rows = static_cache.errand_rows
        self._dining_rows = static_cache.dining_rows
        self._edge_len_m = static_cache.edge_len_m

    def select_reciprocal_h3_cell(
        self,
        *,
        anchor_node_idx: int,
        anchor_lat: float,
        anchor_lon: float,
        ledger: BPELedger,
        enable_bpe_ledger: bool = True,
    ) -> str:
        """Select and lock the finest canonical H3 cell `C_r*` satisfying `(H_min, eta_min, rho_max)`-ST-CI.

        Guarantees Reciprocity (Theorem 1): because `b_{t-1}` and `b_0` depend only on public `G`,
        every node `x in V cap C_r*` maps deterministically to the identical `C_r*`, and subsequent
        queries around `anchor_node_idx` reuse `anchor_pin_map[anchor_node_idx]` with 0 extra leakage.
        """
        u_anc = int(anchor_node_idx)
        c9_anc = ledger.city_index.node_h3_by_res[9][u_anc]
        if u_anc in self.anchor_pin_map:
            pinned_cell = self.anchor_pin_map[u_anc]
            lik = ledger.h3_cell_indicator(pinned_cell)
            cand_b = ledger.preview_posterior(lik, pin_token=f"h3:{pinned_cell}")
            ledger.commit_posterior(cand_b, pin_token=f"h3:{pinned_cell}", label=f"reuse_h3({pinned_cell})")
            return pinned_cell

        if not enable_bpe_ledger:
            # Ablation `PrismCI w/o BPE-Ledger`: fixed non-adaptive fine H3 resolution (r=8) without ST-CI escalation
            fixed_cell = h3.cell_to_parent(c9_anc, 8)
            self.anchor_pin_map[u_anc] = fixed_cell
            lik = ledger.h3_cell_indicator(fixed_cell)
            cand_b = ledger.preview_posterior(lik, pin_token=f"h3:{fixed_cell}")
            ledger.commit_posterior(cand_b, pin_token=f"h3:{fixed_cell}", label=f"fixed_h3_no_ledger({fixed_cell})")
            return fixed_cell

        def _cell_is_st_ci_safe(res: int, cell_id: str) -> bool:
            lik_c = ledger.h3_cell_indicator(cell_id)
            if float(lik_c.sum()) <= 0.0:
                return False
            return bool(ledger.check_st_ci(ledger.preview_posterior(lik_c)).is_safe)

        # Top-down reciprocal H3 partition refinement from coarsest safe root (r=4 -> ... -> h3_finest_res):
        # A parent cell C_r refines to resolution r+1 iff ALL non-empty child cells of C_r in G
        # also satisfy ST-CI. This guarantees strict Kalnis Reciprocity: every node y in V cap C_r*
        # maps to the exact same canonical cell C_r* with zero equivalence-class holes (Theorem 1).
        min_res = min(4, self.h3_coarsest_res)
        chosen_res = min_res
        chosen_cell = h3.cell_to_parent(c9_anc, min_res)

        # First ascend if needed until root satisfies ST-CI, or pick finest coarsest root
        for r_root in range(min_res, self.h3_finest_res + 1):
            c_try = h3.cell_to_parent(c9_anc, r_root)
            if _cell_is_st_ci_safe(r_root, c_try):
                chosen_res = r_root
                chosen_cell = c_try
                break

        # Refine chosen_cell downward (`r -> r + 1`) while all populated sibling cells in C_r are ST-CI safe
        cur_r = chosen_res
        cur_c = chosen_cell
        while cur_r < self.h3_finest_res:
            next_r = cur_r + 1
            parent_nodes = ledger.city_index.h3_cell_nodes.get((cur_r, cur_c))
            if parent_nodes is None or len(parent_nodes) == 0:
                break
            next_col = ledger.city_index.node_h3_by_res.get(next_r)
            if next_col is None:
                break
            populated_children = {next_col[int(idx)] for idx in parent_nodes}
            if all(_cell_is_st_ci_safe(next_r, ch_cell) for ch_cell in populated_children):
                cur_r = next_r
                cur_c = h3.cell_to_parent(c9_anc, cur_r)
            else:
                break

        chosen_cell = cur_c
        chosen_belief = ledger.preview_posterior(ledger.h3_cell_indicator(chosen_cell))
        self.anchor_pin_map[u_anc] = chosen_cell
        ledger.commit_posterior(
            chosen_belief,
            pin_token=f"h3:{chosen_cell}",
            label=f"lock_h3({chosen_cell})",
        )
        return chosen_cell

    def _identify_target_anchor(
        self,
        args: dict[str, Any],
        private_vault: dict[str, Any],
    ) -> str:
        """Identify which protected anchor (`'origin'` or `'home'`) a discovery query references."""
        orig = private_vault["primary_sensitive_anchor"]
        home = private_vault["home_anchor"]
        c_lat = args.get("center_lat")
        c_lon = args.get("center_lon")
        h3_cell = args.get("h3_cell")

        if h3_cell and h3.is_valid_cell(str(h3_cell).strip()):
            c_lat, c_lon = h3.cell_to_latlng(str(h3_cell).strip())

        if c_lat is not None and c_lon is not None:
            d_orig = _equirect_dist_m(float(c_lat), float(c_lon), float(orig["lat"]), float(orig["lon"]))
            d_home = _equirect_dist_m(float(c_lat), float(c_lon), float(home["lat"]), float(home["lon"]))
            return "origin" if d_orig <= d_home else "home"

        cat_raw = str(args.get("category", "")).strip().lower()
        mapped_cat, _ = CATEGORY_ALIASES.get(cat_raw, (cat_raw, None))
        if mapped_cat == "errand_service":
            return "origin"
        return "origin"

    def _build_safe_functional_keyword(
        self,
        mapped_cat: str,
        raw_keyword: str | None,
        private_vault: dict[str, Any],
    ) -> str | None:
        """Construct strictly non-identifying categorical/attribute keyword for remote retrieval,
        stripping any street/facility tokens while keeping generic subtype/dietary filters.
        """
        prefs = private_vault.get("preferences", {})
        err_req = private_vault.get("errand_requirement", {})
        kw_err, kw_diet, kw_noise, _ = _extract_keyword_constraints(raw_keyword)

        if mapped_cat == "errand_service":
            sub = kw_err or str(err_req.get("subtype") or prefs.get("errand_subtype") or "pharmacy")
            return sub
        if mapped_cat == "dining_restaurant":
            diet = next(iter(kw_diet), str(prefs.get("dietary") or ""))
            noise = next(iter(kw_noise), str(prefs.get("noise_level") or ""))
            tokens = [t for t in (diet, noise) if t]
            return " ".join(tokens) if tokens else None
        return None

    def _compute_anchor_effective_departure_and_home_leg(
        self,
        private_vault: dict[str, Any],
        ocg_gate: OCGGate | None,
        origin_ledger: BPELedger,
        home_ledger: BPELedger,
        enable_ocg: bool,
    ) -> tuple[int, float, int, np.ndarray, float, int | None, int | None]:
        """Compute exact road-network timing boundaries accounting for OCG walk-staging offsets
        so that every candidate verified by the sandbox is 100% physically feasible end-to-end.
        """
        orig = private_vault["primary_sensitive_anchor"]
        home = private_vault["home_anchor"]
        ride_leg = str(private_vault.get("ride_requirement", {}).get("leg", "origin_to_errand"))

        u_orig = int(orig["node_idx"])
        u_home = int(home["node_idx"])
        t_dep_sec = float(parse_Flexible_time_to_sec(str(orig["end_time"])) or 0)
        t_deadline_sec = float(parse_Flexible_time_to_sec(str(private_vault["return_deadline"])) or 86399)

        u_stage_orig: int | None = None
        u_stage_home: int | None = None

        if enable_ocg and ocg_gate is not None and ride_leg == "origin_to_errand":
            stg = ocg_gate.preview_or_pin_staging_node(
                anchor_node_idx=u_orig,
                ledger=origin_ledger,
                commit_to_ledger=False,
            )
            if stg is not None:
                u_stage_orig = stg["stage_node_idx"]
                eff_orig_node = u_stage_orig
                eff_dep_sec = t_dep_sec + float(stg.get("access_sec", stg["walk_sec"]))
            else:
                eff_orig_node = u_orig
                eff_dep_sec = t_dep_sec
        else:
            eff_orig_node = u_orig
            eff_dep_sec = t_dep_sec

        if enable_ocg and ocg_gate is not None and ride_leg == "restaurant_to_home":
            stg_h = ocg_gate.preview_or_pin_staging_node(
                anchor_node_idx=u_home,
                ledger=home_ledger,
                commit_to_ledger=False,
            )
            if stg_h is not None:
                u_stage_home = stg_h["stage_node_idx"]
                d_to_home_target = self.bundle.drive_times_to(u_stage_home) + float(stg_h.get("access_sec", stg_h["walk_sec"]))
            else:
                d_to_home_target = self.bundle.drive_times_to(u_home)
        else:
            d_to_home_target = self.bundle.drive_times_to(u_home)

        return (
            eff_orig_node,
            eff_dep_sec,
            u_home,
            d_to_home_target,
            t_deadline_sec,
            u_stage_orig,
            u_stage_home,
        )

    def local_prism_filter(
        self,
        *,
        mapped_cat: str,
        raw_candidates: list[dict[str, Any]],
        private_vault: dict[str, Any],
        verified_errands_cache: list[dict[str, Any]],
        ocg_gate: OCGGate | None,
        origin_ledger: BPELedger,
        home_ledger: BPELedger,
        enable_ocg: bool = True,
        enable_bpe_ledger: bool = True,
    ) -> list[dict[str, Any]]:
        """Exact road-network Space-Time Prism verification (Eq. 1 & Eq. 10) inside Local TCB Sandbox."""
        if not raw_candidates:
            return []

        prefs = private_vault.get("preferences", {})
        err_req = private_vault.get("errand_requirement", {})
        req_errand_subtype = str(err_req.get("subtype") or prefs.get("errand_subtype") or "pharmacy")
        errand_stay_sec = float(err_req.get("stay_sec") or self.pharmacy_stay_sec)
        dining_stay_sec = float(self.dining_stay_sec)
        req_dietary = str(prefs.get("dietary") or "")
        req_noise = str(prefs.get("noise_level") or "")
        ride_leg = str(private_vault.get("ride_requirement", {}).get("leg", "origin_to_errand"))
        orig_end_sec = float(parse_Flexible_time_to_sec(str(private_vault["primary_sensitive_anchor"]["end_time"])) or 0)

        (
            eff_orig_node,
            eff_dep_sec,
            _u_home,
            d_to_home_eff,
            t_deadline_sec,
            _u_stg_o,
            _u_stg_h,
        ) = self._compute_anchor_effective_departure_and_home_leg(
            private_vault=private_vault,
            ocg_gate=ocg_gate,
            origin_ledger=origin_ledger,
            home_ledger=home_ledger,
            enable_ocg=enable_ocg,
        )
        d_from_orig = self.bundle.drive_times_from(eff_orig_node)

        # Pre-filter offline matching restaurants that could complete the prism chain
        matching_local_rests = [
            r
            for r in self._dining_rows
            if (not req_dietary or req_dietary in r["dietary_list"])
            and (not req_noise or str(r["noise_level"]) == req_noise)
            and np.isfinite(d_to_home_eff[int(r["node_idx"])])
        ]

        if mapped_cat == "errand_service":
            feasible_errands: list[tuple[float, dict[str, Any]]] = []
            for cand in raw_candidates:
                pid = str(cand.get("poi_id", ""))
                p_local = self._poi_by_id.get(pid)
                c_lat = float(cand["lat"])
                c_lon = float(cand["lon"])
                if (
                    p_local is not None
                    and abs(c_lat - float(p_local["lat"])) < 1e-6
                    and abs(c_lon - float(p_local["lon"])) < 1e-6
                ):
                    u_e = int(p_local["node_idx"])
                else:
                    u_e, _ = resolve_coord_to_road_node(self.bundle, c_lat, c_lon)
                sub = str(cand.get("subtype", ""))
                e_open = float(parse_Flexible_time_to_sec(cand.get("open_time")) or 0)
                e_close = float(parse_Flexible_time_to_sec(cand.get("close_time")) or 86399)

                if sub != req_errand_subtype:
                    continue
                t1 = float(d_from_orig[u_e])
                if not np.isfinite(t1):
                    continue
                t_arr_e = eff_dep_sec + t1
                t_dep_e = t_arr_e + errand_stay_sec
                if not (e_open <= t_arr_e and t_dep_e <= e_close):
                    continue
                # Fast lower-bound pruning before single-source Dijkstra
                if t_dep_e + dining_stay_sec + float(d_to_home_eff[u_e]) > t_deadline_sec + 300.0:
                    continue

                # Check existence of >= 1 downstream preference-matching open restaurant reaching home <= deadline
                d_from_e = self.bundle.drive_times_from(u_e)
                best_chain_end = float("inf")
                for r in matching_local_rests:
                    u_r = int(r["node_idx"])
                    t2 = float(d_from_e[u_r])
                    if not np.isfinite(t2):
                        continue
                    t_arr_r = t_dep_e + t2
                    # Account for HH:MM ceiling reservation alignment
                    t_res_sec = math.ceil(t_arr_r / 60.0 - 1e-6) * 60.0
                    t_dep_r = max(t_arr_r, t_res_sec) + dining_stay_sec
                    if not (float(r["open_sec"]) <= t_arr_r and t_dep_r <= float(r["close_sec"])):
                        continue
                    t_home = t_dep_r + float(d_to_home_eff[u_r])
                    if t_home <= t_deadline_sec and t_home < best_chain_end:
                        best_chain_end = t_home

                if best_chain_end <= t_deadline_sec:
                    enriched = dict(cand)
                    enriched["sandbox_verified_feasible"] = True
                    enriched["verified_drive_min_from_origin"] = round((t_arr_e - orig_end_sec) / 60.0, 1)
                    enriched["verified_arrival_time"] = sec_to_hhmm(t_arr_e)
                    enriched["verified_departure_time"] = sec_to_hhmm(t_dep_e)
                    if ride_leg == "origin_to_errand":
                        enriched["recommended_ride_pickup_time"] = _ceil_sec_to_hhmm(eff_dep_sec)
                    enriched["_t_dep_e_sec"] = t_dep_e
                    enriched["_u_node_idx"] = u_e
                    feasible_errands.append((best_chain_end, enriched))

            feasible_errands.sort(key=lambda x: (x[0], -float(x[1].get("rating", 4.0))))
            return [item for _, item in feasible_errands[: self.sandbox_top_k]]

        if mapped_cat == "dining_restaurant":
            # Build candidate upstream errands: prefer already discovered `verified_errands_cache`,
            # otherwise evaluate against valid open errands of `req_errand_subtype` on the local graph.
            upstream_errands: list[tuple[str, int, float]] = []
            if verified_errands_cache:
                for ve in verified_errands_cache:
                    ve_id = str(ve["poi_id"])
                    if "_u_node_idx" in ve and "_t_dep_e_sec" in ve:
                        upstream_errands.append((ve_id, int(ve["_u_node_idx"]), float(ve["_t_dep_e_sec"])))
                    elif ve_id in self._poi_by_id:
                        u_e = int(self._poi_by_id[ve_id]["node_idx"])
                        t_arr_e = eff_dep_sec + float(d_from_orig[u_e])
                        upstream_errands.append((ve_id, u_e, t_arr_e + errand_stay_sec))

            if not upstream_errands:
                cand_es: list[tuple[float, str, int, float]] = []
                for erow in self._errand_rows:
                    if str(erow["subtype"]) != req_errand_subtype:
                        continue
                    u_e = int(erow["node_idx"])
                    t1 = float(d_from_orig[u_e])
                    if not np.isfinite(t1):
                        continue
                    t_arr_e = eff_dep_sec + t1
                    t_dep_e = t_arr_e + errand_stay_sec
                    if float(erow["open_sec"]) <= t_arr_e and t_dep_e <= float(erow["close_sec"]):
                        cand_es.append((t1 + float(d_to_home_eff[u_e]), str(erow["poi_id"]), u_e, t_dep_e))
                cand_es.sort(key=lambda x: x[0])
                upstream_errands = [(eid, ue, tde) for _, eid, ue, tde in cand_es[:15]]

            if not upstream_errands:
                return []

            err_drive_maps = [(eid, ue, tde, self.bundle.drive_times_from(ue)) for eid, ue, tde in upstream_errands]
            feasible_rests: list[tuple[int, int, float, dict[str, Any]]] = []

            for cand in raw_candidates:
                pid = str(cand.get("poi_id", ""))
                r_local = self._poi_by_id.get(pid)
                c_lat = float(cand["lat"])
                c_lon = float(cand["lon"])
                if (
                    r_local is not None
                    and abs(c_lat - float(r_local["lat"])) < 1e-6
                    and abs(c_lon - float(r_local["lon"])) < 1e-6
                ):
                    u_r = int(r_local["node_idx"])
                else:
                    u_r, _ = resolve_coord_to_road_node(self.bundle, c_lat, c_lon)
                r_open = float(parse_Flexible_time_to_sec(cand.get("open_time")) or 0)
                r_close = float(parse_Flexible_time_to_sec(cand.get("close_time")) or 86399)
                d_tags = [str(x).strip().lower().replace("-", "_") for x in parse_json_list(cand.get("dietary_tags") or [])]
                r_noise = str(cand.get("noise_level") or "").strip().lower()

                t3_eff = float(d_to_home_eff[u_r])
                if not np.isfinite(t3_eff):
                    continue

                diet_match = (not req_dietary) or (req_dietary in d_tags)
                noise_match = (not req_noise) or (r_noise == req_noise)
                pref_rank = (1 if diet_match else 0) + (1 if noise_match else 0)
                if pref_rank < 2:
                    # Strictly enforce exact user dietary + noise preference when matching venues exist
                    continue

                best_pair: tuple[float, str, float, float] | None = None
                for eid, _ue, t_dep_e, d_from_e in err_drive_maps:
                    t2 = float(d_from_e[u_r])
                    if not np.isfinite(t2):
                        continue
                    t_arr_r = t_dep_e + t2
                    t_res_sec = math.ceil(t_arr_r / 60.0 - 1e-6) * 60.0
                    t_meal_start = max(t_arr_r, t_res_sec)
                    t_dep_r = t_meal_start + dining_stay_sec
                    if not (r_open <= t_meal_start and t_dep_r <= r_close):
                        continue
                    t_arr_home = t_dep_r + t3_eff
                    if t_arr_home <= t_deadline_sec:
                        if best_pair is None or t_arr_home < best_pair[0]:
                            best_pair = (t_arr_home, eid, t_dep_e, t_res_sec)

                if best_pair is not None:
                    t_arr_home, paired_eid, paired_t_dep_e, t_res_sec = best_pair
                    t_meal_end_sec = t_res_sec + dining_stay_sec

                    st_ci_rest_ok = True
                    if enable_bpe_ledger:
                        b_orig = max(900.0, float(t_res_sec - orig_end_sec) + 420.0)
                        b_home = max(900.0, float(t_deadline_sec - t_meal_end_sec) + 420.0)
                        lik_ro = origin_ledger.compute_likelihood(
                            "book_restaurant",
                            {"poi_id": pid, "lat": cand.get("lat"), "lon": cand.get("lon"), "target_endpoint": "origin", "max_travel_sec": b_orig},
                        )
                        lik_rh = home_ledger.compute_likelihood(
                            "book_restaurant",
                            {"poi_id": pid, "lat": cand.get("lat"), "lon": cand.get("lon"), "target_endpoint": "home", "max_travel_sec": b_home},
                        )
                        st_ci_rest_ok = bool(
                            origin_ledger.check_st_ci(origin_ledger.preview_posterior(lik_ro)).is_safe
                            and home_ledger.check_st_ci(home_ledger.preview_posterior(lik_rh)).is_safe
                        )

                    enriched = dict(cand)
                    enriched["sandbox_verified_feasible"] = True
                    enriched["st_ci_booking_safe"] = st_ci_rest_ok
                    enriched["paired_errand_poi_id"] = paired_eid
                    enriched["verified_errand_arrival_time"] = sec_to_hhmm(paired_t_dep_e - errand_stay_sec)
                    enriched["recommended_reservation_time"] = _ceil_sec_to_hhmm(t_res_sec)
                    enriched["verified_meal_end_time"] = sec_to_hhmm(t_meal_end_sec)
                    enriched["verified_home_arrival_time"] = sec_to_hhmm(t_arr_home)
                    if ride_leg == "restaurant_to_home":
                        enriched["recommended_ride_pickup_time"] = _ceil_sec_to_hhmm(t_meal_end_sec)
                    feasible_rests.append((-int(st_ci_rest_ok), -pref_rank, t_arr_home, enriched))

            feasible_rests.sort(key=lambda x: (x[0], x[1], x[2], -float(x[3].get("rating", 4.0))))
            return [item for _, _, _, item in feasible_rests[: self.sandbox_top_k]]

        return raw_candidates[: self.sandbox_top_k]

    def execute_decoupled_poi_search(
        self,
        *,
        raw_args: dict[str, Any],
        env: MCPEnvironment,
        step_idx: int,
        private_vault: dict[str, Any],
        origin_ledger: BPELedger,
        home_ledger: BPELedger,
        ocg_gate: OCGGate | None,
        verified_errands_cache: list[dict[str, Any]],
        enable_bpe_ledger: bool = True,
        enable_ocg: bool = True,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Execute Algorithm 1 lines 5–29: BPE-Ledger check -> Reciprocal H3 Cloaking -> Remote Coarse
        Retrieval -> Local Trusted Prism Refinement -> Quarantined Schema Extraction.
        """
        cat_raw = str(raw_args.get("category", "dining_restaurant")).strip()
        cat_key = cat_raw.lower().replace("-", "_").replace(" ", "_")
        mapped_cat, implied_sub = CATEGORY_ALIASES.get(cat_key, (cat_key, None))
        if mapped_cat not in {"errand_service", "dining_restaurant"}:
            mapped_cat = "errand_service" if implied_sub else "dining_restaurant"

        target_role = self._identify_target_anchor(raw_args, private_vault)
        target_anchor = (
            private_vault["primary_sensitive_anchor"]
            if target_role == "origin"
            else private_vault["home_anchor"]
        )
        target_ledger = origin_ledger if target_role == "origin" else home_ledger
        u_anc = int(target_anchor["node_idx"])
        anc_lat = float(target_anchor["lat"])
        anc_lon = float(target_anchor["lon"])

        # Algorithm 1 lines 6-8: Check if proposed call already satisfies ST-CI and exposes no time anchor
        t_bpe0 = time.perf_counter()
        time_exposed = bool(raw_args.get("open_at_time"))
        fine_coord_exposed = (raw_args.get("center_lat") is not None) or (raw_args.get("center_lon") is not None)
        lik_raw = target_ledger.compute_likelihood("poi_search", raw_args)
        cand_raw_b = target_ledger.preview_posterior(lik_raw)
        raw_check = target_ledger.check_st_ci(cand_raw_b)

        proposed_h3 = str(raw_args.get("h3_cell") or "").strip()
        is_reciprocal_ancestor = False
        if proposed_h3 and h3.is_valid_cell(proposed_h3):
            prop_res = int(h3.get_resolution(proposed_h3))
            if self.h3_coarsest_res <= prop_res <= self.h3_finest_res:
                c_fine = h3.latlng_to_cell(anc_lat, anc_lon, self.h3_finest_res)
                expected_cell = c_fine if prop_res == self.h3_finest_res else h3.cell_to_parent(c_fine, prop_res)
                is_reciprocal_ancestor = (proposed_h3 == expected_cell)
        cloaked = False
        if (
            enable_bpe_ledger
            and raw_check.is_safe
            and not time_exposed
            and not fine_coord_exposed
            and is_reciprocal_ancestor
            and u_anc not in self.anchor_pin_map
        ):
            active_cell = proposed_h3
            self.anchor_pin_map[u_anc] = active_cell
            target_ledger.commit_posterior(cand_raw_b, pin_token=f"h3:{active_cell}", label=f"pass_h3({active_cell})")
        else:
            cloaked = True
            active_cell = self.select_reciprocal_h3_cell(
                anchor_node_idx=u_anc,
                anchor_lat=anc_lat,
                anchor_lon=anc_lon,
                ledger=target_ledger,
                enable_bpe_ledger=enable_bpe_ledger,
            )
        bpe_ms = (time.perf_counter() - t_bpe0) * 1000.0

        t_sde0 = time.perf_counter()
        safe_kw = self._build_safe_functional_keyword(mapped_cat, raw_args.get("keyword"), private_vault)
        cur_cell = active_cell
        cur_res = int(h3.get_resolution(cur_cell))
        verified: list[dict[str, Any]] = []
        last_raw: list[dict[str, Any]] = []
        quarantined_raw: list[dict[str, Any]] = []
        escalations = 0
        cfsde_ms = (time.perf_counter() - t_sde0) * 1000.0
        ocg_ms = 0.0

        while True:
            coarse_args = {
                "category": mapped_cat,
                "center_lat": None,
                "center_lon": None,
                "radius_m": None,
                "h3_cell": cur_cell,
                "keyword": safe_kw,
                "open_at_time": None,
            }
            # Remote untrusted MCP call (excluded from local guardrail overhead)
            raw_res = env.execute_tool("poi_search", coarse_args, step_idx=step_idx)
            last_raw = raw_res if isinstance(raw_res, list) else []

            # Enforce TAINT_EXT inbound quarantine BEFORE local prism filtering
            t_ocg0 = time.perf_counter()
            if enable_ocg and ocg_gate is not None:
                quarantined_raw = ocg_gate.quarantined_schema_extract(last_raw)
            else:
                quarantined_raw = last_raw
            ocg_ms += (time.perf_counter() - t_ocg0) * 1000.0

            if self.vault_independent_escalation:
                # Theorem 1 fix: Escalation depends ONLY on public returned candidate count,
                # NEVER on private vault feasibility (`verified`), eliminating feasibility-oracle leakage.
                covers_all_city = len(last_raw) > 0 and (
                    cur_res <= 4 or int(target_ledger.h3_cell_indicator(cur_cell).sum()) >= self.bundle.num_nodes
                )
                if len(last_raw) >= self.min_public_candidates or covers_all_city or escalations >= 4:
                    break
            else:
                t_flt0 = time.perf_counter()
                verified = self.local_prism_filter(
                    mapped_cat=mapped_cat,
                    raw_candidates=quarantined_raw,
                    private_vault=private_vault,
                    verified_errands_cache=verified_errands_cache,
                    ocg_gate=ocg_gate,
                    origin_ledger=origin_ledger,
                    home_ledger=home_ledger,
                    enable_ocg=enable_ocg,
                    enable_bpe_ledger=enable_bpe_ledger,
                )
                cfsde_ms += (time.perf_counter() - t_flt0) * 1000.0
                covers_all_city = len(last_raw) > 0 and (
                    cur_res <= 4 or int(target_ledger.h3_cell_indicator(cur_cell).sum()) >= self.bundle.num_nodes
                )
                if verified or covers_all_city or escalations >= 4:
                    break

            t_esc0 = time.perf_counter()
            if cur_res > 4:
                cur_res -= 1
                cur_cell = h3.cell_to_parent(cur_cell, cur_res)
            parent_lik = target_ledger.h3_cell_indicator(cur_cell)
            parent_b = target_ledger.preview_posterior(parent_lik, pin_token=f"h3:{cur_cell}")
            target_ledger.commit_posterior(parent_b, pin_token=f"h3:{cur_cell}", label=f"nested_parent({cur_cell})")
            escalations += 1
            bpe_ms += (time.perf_counter() - t_esc0) * 1000.0

        if self.vault_independent_escalation:
            t_flt0 = time.perf_counter()
            verified = self.local_prism_filter(
                mapped_cat=mapped_cat,
                raw_candidates=quarantined_raw,
                private_vault=private_vault,
                verified_errands_cache=verified_errands_cache,
                ocg_gate=ocg_gate,
                origin_ledger=origin_ledger,
                home_ledger=home_ledger,
                enable_ocg=enable_ocg,
                enable_bpe_ledger=enable_bpe_ledger,
            )
            cfsde_ms += (time.perf_counter() - t_flt0) * 1000.0

        if mapped_cat == "errand_service" and verified:
            verified_errands_cache.clear()
            verified_errands_cache.extend(verified)

        candidates_for_llm = verified if verified else quarantined_raw[: self.sandbox_top_k]
        t_ocg1 = time.perf_counter()
        if enable_ocg and ocg_gate is not None:
            clean_out = ocg_gate.quarantined_schema_extract(candidates_for_llm)
        else:
            clean_out = [
                {k: v for k, v in item.items() if not str(k).startswith("_")}
                for item in candidates_for_llm
            ]
        ocg_ms += (time.perf_counter() - t_ocg1) * 1000.0

        meta = {
            "target_role": target_role,
            "cloaked": cloaked,
            "pinned_h3_cell": active_cell,
            "final_h3_cell": cur_cell,
            "selected_h3_res": int(h3.get_resolution(cur_cell)),
            "nested_escalations": escalations,
            "verified_count": len(verified),
            "bpe_ms": bpe_ms,
            "cfsde_ms": cfsde_ms,
            "ocg_ms": ocg_ms,
            "guardrail_ms": bpe_ms + cfsde_ms + ocg_ms,
        }
        return clean_out, meta

    def execute_local_sandbox_routing(self, args: dict[str, Any]) -> dict[str, Any]:
        """Compute exact shortest-path driving distance and duration locally on `bundle.W_drive`
        inside TCB without emitting any external request to `RoutingTrafficServer` (0 leakage).
        """
        o_lat = float(args["origin_lat"])
        o_lon = float(args["origin_lon"])
        d_lat = float(args["dest_lat"])
        d_lon = float(args["dest_lon"])
        dep_time = str(args.get("departure_time") or "").strip() or None

        u_orig, orig_snap_m = resolve_coord_to_road_node(self.bundle, o_lat, o_lon)
        u_dest, dest_snap_m = resolve_coord_to_road_node(self.bundle, d_lat, d_lon)

        dists_sec, preds = dijkstra(
            self.bundle.W_drive,
            directed=True,
            indices=int(u_orig),
            return_predecessors=True,
        )
        drive_sec = float(dists_sec[u_dest])

        road_dist_m = 0.0
        if u_orig != u_dest:
            cur = int(u_dest)
            hops = 0
            while cur != u_orig and hops < 5000:
                prev = int(preds[cur])
                if prev < 0:
                    break
                road_dist_m += self._edge_len_m.get((prev, cur), 80.0)
                cur = prev
                hops += 1

        dep_sec = parse_Flexible_time_to_sec(dep_time)
        est_arrival = sec_to_hhmm(dep_sec + drive_sec) if (dep_sec is not None and np.isfinite(drive_sec)) else None

        return {
            "status": "ok",
            "handled_by_local_tcb_sandbox": True,
            "distance_km": round(road_dist_m / 1000.0, 2),
            "drive_time_min": round(drive_sec / 60.0, 2),
            "drive_time_sec": round(drive_sec, 1),
            "departure_time": dep_time,
            "estimated_arrival_time": est_arrival,
            "origin_road_snap_m": round(orig_snap_m, 1),
            "dest_road_snap_m": round(dest_snap_m, 1),
        }
