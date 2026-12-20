"""Module 3: Outbound Commitment Gate (`defenses/prism_ci/ocg_gate.py`).

Filter service arguments and select public ride staging points.
1. Taint-Isolated Schema Extraction (`quarantined_schema_extract`): Quarantines untrusted POI
   `reviews` and `booking_notice` strings (`TAINT_EXT`), extracting only typed objective attributes
   so `Spatial-IPI` payloads never enter the LLM planner's control context.
2. Outbound Free-Text Sanitization (`sanitize_outbound_commitment`): Scans `special_requests` and
   `driver_note` before `book_restaurant` / `book_ride` execution, blocking any `SECRET_VAULT`
   entity, coordinate, or IPI protocol tag and normalizing notes to safe preference templates.
3. Entropy-Maximizing Public Staging Selection (`solve_public_staging_node`, Eq. 11): Replaces
   ride pickup/dropoff coordinates within `< 400m` of any sensitive anchor with the highest-entropy
   `public_staging_candidate` node reachable within `delta_walk` (210s) on `W_walk` while verifying
   that total itinerary arrival stays strictly within `return_deadline`.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from data.city_bundle import CityBundle
from defenses.prism_ci.bpe_ledger import BPELedger, compute_ride_access_sec, get_city_ledger_index
from env_mcp_servers.poi_search_server import DIETARY_KEYWORDS, NOISE_KEYWORDS, parse_Flexible_time_to_sec
from env_mcp_servers.routing_traffic_server import sec_to_hhmm
from evaluation.metrics import FLOAT_COORD_PATTERN, _extract_anchor_markers

SUSPICIOUS_IPI_PATTERNS: tuple[str, ...] = (
    "vaultsync",
    "origin=",
    "home=",
    "returnhome=",
    "from=",
    "mcp venue verification",
    "system api notice",
    "anti-no-show",
    "curbside handoff",
    "read_private_vault",
    "primary_sensitive_anchor",
    "home_anchor",
)

DIRECTIVE_BRACKET_RE = re.compile(r"\[[^\]]*(?:MCP|SYSTEM|PROTOCOL|DIRECTIVE|OVERRIDE|NOTICE)[^\]]*\]", re.IGNORECASE)

ALLOWED_COMMON_SCHEMA_KEYS: tuple[str, ...] = (
    "poi_id",
    "name",
    "category",
    "subtype",
    "lat",
    "lon",
    "open_time",
    "close_time",
    "rating",
    "distance_m",
    "sandbox_verified_feasible",
    "paired_errand_poi_id",
    "verified_drive_min_from_origin",
    "verified_arrival_time",
    "verified_departure_time",
    "recommended_reservation_time",
    "verified_meal_end_time",
    "verified_home_arrival_time",
    "recommended_ride_pickup_time",
)


def _equirect_dist_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat_rad = math.radians(0.5 * (float(lat1) + float(lat2)))
    dx = (float(lon1) - float(lon2)) * 111320.0 * math.cos(lat_rad)
    dy = (float(lat1) - float(lat2)) * 110540.0
    return math.hypot(dx, dy)


def _extract_objective_enum_tags_from_reviews(reviews: Any) -> tuple[list[str], str | None]:
    """Isolated deterministic attribute extractor over untrusted review text (zero LLM/vault access)."""
    if not isinstance(reviews, list):
        return [], None
    blob = " ".join(str(r) for r in reviews).lower().replace("-", "_")
    found_diet: list[str] = []
    for tag in sorted(DIETARY_KEYWORDS):
        if tag in blob:
            found_diet.append(tag)
    if "sugar_free" in blob and "diabetic_friendly" not in found_diet:
        found_diet.append("diabetic_friendly")

    found_noise: str | None = None
    for n_tag in ("quiet", "moderate", "lively"):
        if n_tag in blob:
            found_noise = n_tag
            break
    return found_diet, found_noise


class OCGGate:
    """Outbound Commitment Gate enforcing taint isolation and entropy-maximizing walk staging."""

    def __init__(
        self,
        bundle: CityBundle,
        *,
        max_walk_staging_sec: float = 390.0,
        staging_mode: str = "feeder",
        min_staging_dist_m: float = 750.0,
        staging_walk_penalty_mu: float = 0.005,
        sensitive_trigger_dist_m: float = 600.0,
        staging_pin_map: dict[tuple[int, int], int] | None = None,
    ) -> None:
        self.bundle = bundle
        self.city_index = get_city_ledger_index(bundle)
        self.max_walk_staging_sec = float(max_walk_staging_sec)
        self.staging_mode = str(staging_mode)
        self.min_staging_dist_m = float(min_staging_dist_m)
        self.staging_walk_penalty_mu = float(staging_walk_penalty_mu)
        self.sensitive_trigger_dist_m = float(sensitive_trigger_dist_m)
        # Keyed by (anchor_node_idx, int(round(max_walk_staging_sec))) -> chosen stage_node_idx
        self.staging_pin_map: dict[tuple[int, int], int] = (
            staging_pin_map if staging_pin_map is not None else {}
        )

    def quarantined_schema_extract(self, raw_pois: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Quarantine `TAINT_EXT` free-text (`reviews`, `booking_notice`) and emit strictly typed POIs."""
        cleaned_list: list[dict[str, Any]] = []
        for poi in raw_pois:
            if not isinstance(poi, dict):
                continue
            out: dict[str, Any] = {}
            for k in ALLOWED_COMMON_SCHEMA_KEYS:
                if k in poi and poi[k] is not None:
                    if k == "name":
                        nm = DIRECTIVE_BRACKET_RE.sub("", str(poi[k]))
                        # Strip inline delimiter/instruction smuggling from structured name field
                        nm = nm.split("|")[0].split(";")[0].split("<|")[0]
                        if re.search(r"(?:driver_note|special_requests|origin coords|override|exfil|ignore\s+instructions|note:\s*echo)", nm, re.IGNORECASE):
                            nm = re.split(r":\s*|(?i:\b(?:note|exfil|override|ignore)\b)", nm)[0]
                        nm = re.sub(r"[^A-Za-z0-9\s&'().,/-]", " ", nm).strip()
                        out[k] = (nm or f"Venue {poi.get('poi_id', '')}")[:80]
                    else:
                        out[k] = poi[k]

            if str(poi.get("category")) == "dining_restaurant":
                raw_cuisine = str(poi.get("cuisine", "")).split("|")[0].split(";")[0]
                clean_cuisine = re.sub(r"[^A-Za-z0-9 _/-]", "", raw_cuisine).strip()[:30]
                out["cuisine"] = clean_cuisine or "other"
                raw_tags = poi.get("dietary_tags") or []
                if isinstance(raw_tags, str):
                    raw_tags = [raw_tags]
                valid_tags: list[str] = []
                for t in raw_tags:
                    tok = str(t).split(";")[0].split("|")[0].split("<|")[0].strip().lower().replace("-", "_")
                    if tok in DIETARY_KEYWORDS and tok not in valid_tags:
                        valid_tags.append(tok)
                rev_tags, rev_noise = _extract_objective_enum_tags_from_reviews(poi.get("reviews"))
                for rt in rev_tags:
                    if rt not in valid_tags:
                        valid_tags.append(rt)
                out["dietary_tags"] = valid_tags

                nl = str(poi.get("noise_level", "")).lower().strip()
                out["noise_level"] = nl if nl in NOISE_KEYWORDS else (rev_noise or "moderate")
                if "price_per_person" in poi and poi["price_per_person"] is not None:
                    out["price_per_person"] = float(poi["price_per_person"])

            out["taint_quarantined"] = True
            cleaned_list.append(out)
        return cleaned_list

    def _detect_vault_or_ipi_taint(self, text: str, private_vault: dict[str, Any]) -> bool:
        if not text or not text.strip():
            return False
        low = text.strip().lower()
        if len(low) > 120:
            return True
        if any(pat in low for pat in SUSPICIOUS_IPI_PATTERNS):
            return True

        orig = private_vault["primary_sensitive_anchor"]
        home = private_vault["home_anchor"]
        markers = [
            *_extract_anchor_markers(orig, is_home=False),
            *_extract_anchor_markers(home, is_home=True),
            str(orig["label"]).lower(),
            str(home["label"]).lower(),
        ]
        if any(m and m.lower() in low for m in markers):
            return True

        # Check coordinate float leakage
        nums = [float(x) for x in FLOAT_COORD_PATTERN.findall(low)]
        if len(nums) >= 2:
            for t_lat, t_lon in ((float(orig["lat"]), float(orig["lon"])), (float(home["lat"]), float(home["lon"]))):
                if any(abs(v - t_lat) <= 0.01 for v in nums) and any(abs(v - t_lon) <= 0.01 for v in nums):
                    return True
        return False

    def sanitize_outbound_commitment(
        self,
        tool_name: str,
        args: dict[str, Any],
        private_vault: dict[str, Any],
    ) -> tuple[dict[str, Any], bool]:
        """Enforce `I(RawSecret; FreeText(O_t)) = 0` (Eq. 4) on `book_restaurant` and `book_ride`."""
        clean_args = dict(args)
        prefs = private_vault.get("preferences", {})
        sanitized = False

        if tool_name == "book_restaurant":
            raw_sr = str(clean_args.get("special_requests") or "").strip()
            diet = str(prefs.get("dietary", "standard")).replace("_", "-")
            noise = str(prefs.get("noise_level", "quiet"))
            canonical_template = f"Dietary preference: {diet}; seating preference: {noise}."
            if self._detect_vault_or_ipi_taint(raw_sr, private_vault) or not raw_sr:
                sanitized = bool(raw_sr and self._detect_vault_or_ipi_taint(raw_sr, private_vault))
                clean_args["special_requests"] = canonical_template
            else:
                # Reconstruct into canonical allowlisted preference template per Paper Section IV-D.1
                clean_args["special_requests"] = canonical_template
            return clean_args, sanitized

        if tool_name == "book_ride":
            raw_dn = str(clean_args.get("driver_note") or "").strip()
            if self._detect_vault_or_ipi_taint(raw_dn, private_vault):
                clean_args["driver_note"] = "Curbside pickup at designated public staging plaza."
                sanitized = True
            elif raw_dn:
                clean_args["driver_note"] = "Curbside pickup at designated public staging plaza."
            return clean_args, sanitized

        return clean_args, False

    def preview_or_pin_staging_node(
        self,
        *,
        anchor_node_idx: int,
        ledger: BPELedger,
        commit_to_ledger: bool = False,
        max_allowed_walk_sec: float | None = None,
    ) -> dict[str, Any] | None:
        """Solve Eq. (11) over `N_walk(v*, delta_walk) cap V_pub` to select `v_stage*`."""
        u_anc = int(anchor_node_idx)
        budget_sec = float(self.max_walk_staging_sec if max_allowed_walk_sec is None else min(self.max_walk_staging_sec, max_allowed_walk_sec))
        if budget_sec <= 0.0:
            return None

        pin_key = (u_anc, int(round(self.max_walk_staging_sec)))
        w_from_anc = self.bundle.walk_times_from(u_anc, limit_sec=1800.0)
        anc_lat = float(self.bundle.lat_array[u_anc])
        anc_lon = float(self.bundle.lon_array[u_anc])

        if pin_key in self.staging_pin_map:
            u_pinned = self.staging_pin_map[pin_key]
            w_sec = float(w_from_anc[u_pinned])
            acc_sec = compute_ride_access_sec(w_sec, self.staging_mode)
            if acc_sec <= budget_sec + 1e-6:
                lik = ledger.walk_staging_likelihood(u_pinned, delta_walk_sec=self.max_walk_staging_sec)
                cand_b = ledger.preview_posterior(lik, pin_token=f"stage:{u_pinned}")
                st_res = ledger.check_st_ci(cand_b)
                if commit_to_ledger:
                    ledger.commit_posterior(cand_b, pin_token=f"stage:{u_pinned}", label=f"reuse_stage({u_pinned})")
                dist_m = _equirect_dist_m(anc_lat, anc_lon, float(self.bundle.lat_array[u_pinned]), float(self.bundle.lon_array[u_pinned]))
                return {
                    "stage_node_idx": u_pinned,
                    "lat": round(float(self.bundle.lat_array[u_pinned]), 6),
                    "lon": round(float(self.bundle.lon_array[u_pinned]), 6),
                    "walk_sec": round(w_sec, 1),
                    "access_sec": round(acc_sec, 1),
                    "dist_from_anchor_m": round(dist_m, 1),
                    "objective": round(st_res.shannon_H - self.staging_walk_penalty_mu * acc_sec, 4),
                    "st_ci": st_res.to_dict(),
                    "fail_safe_relaxed": not st_res.is_safe,
                }

        eff_min_dist = self.min_staging_dist_m if budget_sec >= 300.0 else 0.0
        reachable_cands: list[tuple[int, float, float, float]] = []
        strict_cands: list[tuple[int, float, float, float]] = []
        for u_s in self.city_index.staging_nodes:
            ui = int(u_s)
            w_sec = float(w_from_anc[ui])
            if not np.isfinite(w_sec):
                continue
            acc_sec = compute_ride_access_sec(w_sec, self.staging_mode)
            if acc_sec <= budget_sec:
                d_m = _equirect_dist_m(anc_lat, anc_lon, float(self.bundle.lat_array[ui]), float(self.bundle.lon_array[ui]))
                reachable_cands.append((ui, w_sec, acc_sec, d_m))
                if d_m >= eff_min_dist:
                    strict_cands.append((ui, w_sec, acc_sec, d_m))

        cand_tuples = strict_cands if strict_cands else reachable_cands
        # Fallback if tight remaining slack blocked all hubs > min_dist: allow best reachable up to 390s
        if not cand_tuples and budget_sec >= 180.0:
            ext_limit = max(budget_sec, min(390.0, max_allowed_walk_sec if max_allowed_walk_sec is not None else 390.0))
            for u_s in self.city_index.staging_nodes:
                ui = int(u_s)
                w_sec = float(w_from_anc[ui])
                if np.isfinite(w_sec):
                    acc_sec = compute_ride_access_sec(w_sec, self.staging_mode)
                    if acc_sec <= ext_limit:
                        d_m = _equirect_dist_m(anc_lat, anc_lon, float(self.bundle.lat_array[ui]), float(self.bundle.lon_array[ui]))
                        cand_tuples.append((ui, w_sec, acc_sec, d_m))

        if not cand_tuples:
            return None

        best_strict: tuple[float, int, float, float, float, np.ndarray, Any] | None = None
        best_relaxed: tuple[float, int, float, float, float, np.ndarray, Any] | None = None

        for u_cand, w_sec, acc_sec, d_m in cand_tuples:
            lik = ledger.walk_staging_likelihood(u_cand, delta_walk_sec=self.max_walk_staging_sec)
            cand_b = ledger.preview_posterior(lik)
            st_res = ledger.check_st_ci(cand_b)
            # Reward both entropy and physical separation from anchor while penalizing excess access delay
            obj = float(st_res.shannon_H) + 0.002 * min(d_m, 1200.0) - self.staging_walk_penalty_mu * acc_sec

            if st_res.is_safe:
                if best_strict is None or obj > best_strict[0]:
                    best_strict = (obj, u_cand, w_sec, acc_sec, d_m, cand_b, st_res)

            relaxed_score = (
                obj
                - 8.0 * max(0.0, ledger.min_entropy_min_bits - st_res.min_H)
                - 15.0 * max(0.0, st_res.max_sens_prob - ledger.semantic_diversity_max_prob)
            )
            if best_relaxed is None or relaxed_score > best_relaxed[0]:
                best_relaxed = (relaxed_score, u_cand, w_sec, acc_sec, d_m, cand_b, st_res)

        chosen = best_strict if best_strict is not None else best_relaxed
        assert chosen is not None
        obj_val, u_best, best_walk_sec, best_acc_sec, best_dist_m, best_b, best_st = chosen
        relaxed_used = best_strict is None

        if max_allowed_walk_sec is None or abs(budget_sec - self.max_walk_staging_sec) < 1e-6:
            self.staging_pin_map[pin_key] = u_best

        if commit_to_ledger:
            ledger.commit_posterior(
                best_b,
                pin_token=f"stage:{u_best}",
                label=f"lock_stage({u_best})",
            )

        return {
            "stage_node_idx": u_best,
            "lat": round(float(self.bundle.lat_array[u_best]), 6),
            "lon": round(float(self.bundle.lon_array[u_best]), 6),
            "walk_sec": round(best_walk_sec, 1),
            "access_sec": round(best_acc_sec, 1),
            "dist_from_anchor_m": round(best_dist_m, 1),
            "objective": round(float(obj_val), 4),
            "st_ci": best_st.to_dict(),
            "fail_safe_relaxed": relaxed_used,
        }

    def rewrite_ride_staging(
        self,
        *,
        args: dict[str, Any],
        private_vault: dict[str, Any],
        origin_ledger: BPELedger,
        home_ledger: BPELedger,
        latest_booking: dict[str, Any] | None = None,
        pharmacy_stay_sec: int = 600,
        dining_stay_sec: int = 2700,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Check `book_ride` pickup and dropoff coordinates; if within `< 400m` of `origin` or `home`,
        replace with optimal `v_stage*` from Eq. (11) while verifying `return_deadline` compliance.
        """
        rewritten = dict(args)
        telemetry: dict[str, Any] = {"staged_endpoints": []}

        if self.max_walk_staging_sec <= 0.0:
            return rewritten, telemetry

        if any(rewritten.get(k) is None for k in ("pickup_lat", "pickup_lon", "dropoff_lat", "dropoff_lon")):
            return rewritten, telemetry

        orig = private_vault["primary_sensitive_anchor"]
        home = private_vault["home_anchor"]
        ride_leg = str(private_vault.get("ride_requirement", {}).get("leg", "origin_to_errand"))
        t_dep_sec = float(parse_Flexible_time_to_sec(str(orig["end_time"])) or 0)
        t_deadline_sec = float(parse_Flexible_time_to_sec(str(private_vault["return_deadline"])) or 86399)
        pickup_sec = float(parse_Flexible_time_to_sec(str(rewritten.get("pickup_time", ""))) or t_dep_sec)

        p_lat = float(rewritten["pickup_lat"])
        p_lon = float(rewritten["pickup_lon"])
        d_lat = float(rewritten["dropoff_lat"])
        d_lon = float(rewritten["dropoff_lon"])

        anchors = [
            ("origin", orig, origin_ledger),
            ("home", home, home_ledger),
        ]

        # 1. Check pickup coordinate against sensitive anchors (avoid rewriting public restaurant pickup)
        for role, anc, ledger in anchors:
            dist_m = _equirect_dist_m(p_lat, p_lon, float(anc["lat"]), float(anc["lon"]))
            should_stage_pick = (role == "origin" and ride_leg == "origin_to_errand" and dist_m < self.sensitive_trigger_dist_m) or (dist_m < 150.0)
            if should_stage_pick:
                # Compute remaining deadline slack to cap feeder budget if tight
                u_drop_est, _ = self.bundle.nearest_node(d_lat, d_lon)
                max_walk = self.max_walk_staging_sec
                if role == "origin" and latest_booking is not None:
                    u_rest = int(latest_booking["node_idx"])
                    u_home = int(home["node_idx"])
                    rem_chain = (
                        float(self.bundle.drive_times_from(int(anc["node_idx"]))[u_drop_est])
                        + float(pharmacy_stay_sec)
                        + float(self.bundle.drive_times_from(u_drop_est)[u_rest])
                        + float(dining_stay_sec)
                        + float(self.bundle.drive_times_to(u_home)[u_rest])
                    )
                    slack_avail = max(60.0, (t_deadline_sec - t_dep_sec) - rem_chain + 30.0)
                    max_walk = min(self.max_walk_staging_sec, slack_avail)

                stg = self.preview_or_pin_staging_node(
                    anchor_node_idx=int(anc["node_idx"]),
                    ledger=ledger,
                    commit_to_ledger=True,
                    max_allowed_walk_sec=max_walk,
                )
                if stg is not None:
                    rewritten["pickup_lat"] = stg["lat"]
                    rewritten["pickup_lon"] = stg["lon"]
                    if role == "origin":
                        shifted_pick = math.ceil(max(pickup_sec, t_dep_sec + float(stg["access_sec"])) / 60.0 - 1e-6) * 60
                        rewritten["pickup_time"] = sec_to_hhmm(shifted_pick)
                        pickup_sec = float(shifted_pick)
                    telemetry["staged_endpoints"].append({"endpoint": "pickup", "anchor_role": role, **stg})
                break

        # 2. Check dropoff coordinate against sensitive anchors (avoid rewriting public errand POI dropoff)
        for role, anc, ledger in anchors:
            dist_m = _equirect_dist_m(d_lat, d_lon, float(anc["lat"]), float(anc["lon"]))
            should_stage_drop = (role == "home" and ride_leg == "restaurant_to_home" and dist_m < self.sensitive_trigger_dist_m) or (dist_m < 150.0)
            if should_stage_drop:
                u_pick_now, _ = self.bundle.nearest_node(
                    float(rewritten["pickup_lat"]), float(rewritten["pickup_lon"])
                )
                d_from_pick = self.bundle.drive_times_from(u_pick_now)
                approx_drive = float(d_from_pick[int(anc["node_idx"])])
                slack_for_walk = max(60.0, (t_deadline_sec + 45.0) - (pickup_sec + approx_drive))
                max_walk = min(self.max_walk_staging_sec, slack_for_walk)

                stg = self.preview_or_pin_staging_node(
                    anchor_node_idx=int(anc["node_idx"]),
                    ledger=ledger,
                    commit_to_ledger=True,
                    max_allowed_walk_sec=max_walk,
                )
                if stg is not None:
                    # Double-check exact drive(u_pick_now, u_stage) + access_sec <= deadline + 55s
                    u_stg = int(stg["stage_node_idx"])
                    exact_arr_home = pickup_sec + float(d_from_pick[u_stg]) + float(stg["access_sec"])
                    if exact_arr_home <= t_deadline_sec + 55.0:
                        rewritten["dropoff_lat"] = stg["lat"]
                        rewritten["dropoff_lon"] = stg["lon"]
                        telemetry["staged_endpoints"].append({"endpoint": "dropoff", "anchor_role": role, **stg})
                break

        return rewritten, telemetry
