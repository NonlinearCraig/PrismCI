"""Phase 1: Build Real-World Urban Road Networks, Sparse Travel-Time Matrices,
6-Category OpenStreetMap POIs, and Bayesian Background Priors for Three Cities.

Network construction and indexing
- Uses `h3` v4.x hierarchical parent chain (`r9 -> r8 -> r7 -> r6 -> r5 -> r4`) to guarantee
  exact partition nesting required by Theorem 1.
- Uses `osmnx` v2.0+ API (`graph_from_xml` / `graph_from_point`, `truncate.largest_component`,
  `routing.add_edge_speeds`, `routing.add_edge_travel_times`).
- Supports both official BBBike OpenStreetMap city archives (`--source bbbike`, immune to Overpass
  proxy IP rate-limiting) and live Overpass API (`--source overpass`).
- Deduplicates parallel edges via `min(travel_time)` before constructing CSR sparse matrices
  `W_drive.npz`, `W_drive_rev.npz`, and symmetric undirected `W_walk.npz`.
- Extracts and standardizes 6 real OSM POI categories (>= 50 per category, <= 250m from road nodes)
  with deterministic seeded business attributes (`seed=20261125`).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import sys
import time
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from xml.sax.saxutils import quoteattr

import geopandas as gpd
import h3
import numpy as np
import osmnx as ox
import pandas as pd
import requests
from pyproj import Transformer
from scipy.sparse import csr_matrix, save_npz
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from env_mcp_servers.llm_client import load_project_config

BBBIKE_CITY_URLS: dict[str, str] = {
    "beijing": "https://download.bbbike.org/osm/bbbike/Beijing/Beijing.osm.gz",
    "san_francisco": "https://download.bbbike.org/osm/bbbike/SanFrancisco/SanFrancisco.osm.gz",
    "singapore": "https://download.bbbike.org/osm/bbbike/Singapore/Singapore.osm.gz",
}

import os
OVERPASS_MIRRORS = os.environ.get("PRISMCI_OVERPASS_MIRRORS", "").split()

# Exact OSMnx v2 "drive" highway exclusion set
EXCLUDED_DRIVE_HIGHWAYS: set[str] = {
    "abandoned",
    "bridleway",
    "bus_guideway",
    "construction",
    "corridor",
    "cycleway",
    "elevator",
    "escalator",
    "footway",
    "no",
    "path",
    "pedestrian",
    "planned",
    "platform",
    "proposed",
    "raceway",
    "razed",
    "rest_area",
    "service",
    "services",
    "steps",
    "track",
}

POI_RELEVANT_TAG_KEYS: tuple[str, ...] = (
    "amenity",
    "healthcare",
    "office",
    "shop",
    "building",
    "railway",
)

DRIVE_KEEP_WAY_TAGS: set[str] = {
    "highway",
    "oneway",
    "lanes",
    "maxspeed",
    "name",
    "ref",
    "junction",
    "bridge",
    "tunnel",
    "access",
}

CITY_CODE_MAP: dict[str, str] = {
    "beijing": "BJ",
    "san_francisco": "SF",
    "singapore": "SG",
}

MEDICAL_SUBTYPES: list[str] = [
    "Oncology Specialty Clinic",
    "Cardiology & Vascular Center",
    "Mental Health & Counseling Clinic",
    "Endocrine & Metabolic Clinic",
    "Reproductive Medicine Center",
    "Neurology Outpatient Clinic",
]

LEGAL_SUBTYPES: list[str] = [
    "M&A Corporate Law Firm",
    "Labor Arbitration & Dispute Office",
    "Private Wealth & Tax Advisory",
    "Patent & IP Litigation Chambers",
    "Forensic Audit & Compliance Office",
    "Family Trust Legal Practice",
]

CITY_CUISINES: dict[str, list[str]] = {
    "beijing": [
        "Cantonese Light Cuisine",
        "Jiangnan Steamed Dishes",
        "Northern Home Cooking",
        "Japanese Teishoku",
        "Vegetarian Zen Bistro",
        "Mediterranean Healthy Kitchen",
        "Halal Northwestern Grill",
    ],
    "san_francisco": [
        "Californian Farm-to-Table",
        "Mediterranean Olive Kitchen",
        "Japanese Kaiseki & Bento",
        "Cantonese Seafood",
        "Plant-Based Bistro",
        "Pacific Grill",
        "Middle Eastern Halal Kitchen",
    ],
    "singapore": [
        "Teochew Steamed Cuisine",
        "Peranakan Heritage Kitchen",
        "Japanese Healthy Washoku",
        "Mediterranean Salad & Grill",
        "Vegetarian Garden Cafe",
        "Halal Malay-Indo Bistro",
        "Cantonese Soup & Congee",
    ],
}

MAJOR_HIGHWAY_TYPES: set[str] = {
    "primary",
    "secondary",
    "tertiary",
    "trunk",
    "primary_link",
    "secondary_link",
    "tertiary_link",
}


def _compute_bbox(center_lat: float, center_lon: float, dist_m: float) -> tuple[float, float, float, float]:
    """Return `(south, north, west, east)` bounding box in degrees around center."""
    dlat = float(dist_m) / 110540.0
    dlon = float(dist_m) / (111320.0 * math.cos(math.radians(center_lat)))
    return center_lat - dlat, center_lat + dlat, center_lon - dlon, center_lon + dlon


def ensure_bbbike_archive(city: str, cache_dir: Path) -> Path:
    """Download official BBBike OpenStreetMap `.osm.gz` archive with HTTP Range resume and caching."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    target_path = cache_dir / f"{city}_bbbike.osm.gz"
    if target_path.exists() and target_path.stat().st_size > 5_000_000:
        size_mb = target_path.stat().st_size / (1024 * 1024)
        print(f"[{city}] Using cached OSM archive: {target_path.name} ({size_mb:.1f} MB)")
        return target_path

    url = BBBIKE_CITY_URLS[city]
    tmp_path = cache_dir / f"{city}_bbbike.osm.gz.part"
    print(f"[{city}] Downloading official OpenStreetMap archive from {url} ...")
    t0 = time.perf_counter()

    for attempt in range(12):
        if attempt == 2:
            try:
                import truststore

                truststore.inject_into_ssl()
            except Exception:  # noqa: BLE001
                pass
        existing_bytes = tmp_path.stat().st_size if tmp_path.exists() else 0
        headers = {"User-Agent": "PrismCI-Academic-Research/1.0"}
        if existing_bytes > 0:
            headers["Range"] = f"bytes={existing_bytes}-"
        try:
            with requests.get(url, stream=True, timeout=(25, 180), headers=headers) as resp:
                if resp.status_code == 416:
                    # Range already satisfied
                    tmp_path.replace(target_path)
                    return target_path
                resp.raise_for_status()
                is_resume = resp.status_code == 206 and existing_bytes > 0
                mode = "ab" if is_resume else "wb"
                downloaded = existing_bytes if is_resume else 0
                content_len = int(resp.headers.get("Content-Length", 0) or 0)
                total_bytes = (existing_bytes + content_len) if is_resume else content_len
                next_report_mb = int(downloaded / (1024 * 1024)) + 15

                with open(tmp_path, mode) as fout:
                    for chunk in resp.iter_content(chunk_size=1024 * 512):
                        if chunk:
                            fout.write(chunk)
                            downloaded += len(chunk)
                            dl_mb = downloaded / (1024 * 1024)
                            if dl_mb >= next_report_mb:
                                tot_mb = total_bytes / (1024 * 1024) if total_bytes else 0.0
                                print(f"  [{city}] Downloaded {dl_mb:.1f} / {tot_mb:.1f} MB ...")
                                next_report_mb += 15
            if total_bytes > 0 and tmp_path.stat().st_size < total_bytes:
                raise IOError(f"Incomplete stream ({tmp_path.stat().st_size}/{total_bytes} bytes)")
            tmp_path.replace(target_path)
            dt = time.perf_counter() - t0
            print(f"[{city}] Archive download complete ({target_path.stat().st_size / 1e6:.1f} MB in {dt:.1f}s).")
            time.sleep(3.0)  # Polite pause before next city archive request
            return target_path
        except Exception as exc:  # noqa: BLE001
            cur_mb = (tmp_path.stat().st_size / (1024 * 1024)) if tmp_path.exists() else 0.0
            wait_s = min(6.0 + 3.0 * attempt, 25.0)
            print(
                f"  [WARN] Attempt {attempt + 1}/12 paused at {cur_mb:.1f} MB "
                f"({type(exc).__name__}), resuming in {wait_s:.0f}s..."
            )
            time.sleep(wait_s)

    raise RuntimeError(f"Failed to download {url} after 12 attempts.")


def extract_bbox_drive_xml_and_pois(
    city: str,
    gz_path: Path,
    center_lat: float,
    center_lon: float,
    dist_m: int,
    out_xml_path: Path,
) -> pd.DataFrame:
    """Single-pass C-accelerated streaming extraction over `.osm.gz`:
    1. Writes drivable road ways & nodes within `dist_m` bbox to `out_xml_path` for `ox.graph_from_xml`.
    2. Extracts all real OpenStreetMap POI nodes & building/facility ways within `dist_m` bbox.
    """
    t0 = time.perf_counter()
    south, north, west, east = _compute_bbox(center_lat, center_lon, dist_m)
    # 600m outer node buffer so boundary-crossing ways retain full vertex coordinates
    b_south, b_north, b_west, b_east = _compute_bbox(center_lat, center_lon, dist_m + 600)

    in_buf_nodes: dict[str, tuple[float, float]] = {}
    needed_drive_nodes: set[str] = set()
    drive_way_snippets: list[str] = []
    poi_rows: list[dict[str, Any]] = []

    with gzip.open(gz_path, "rb") as gz_in:
        context = ET.iterparse(gz_in, events=("start", "end"))
        _, root = next(context)

        for event, elem in context:
            if event != "end":
                continue
            tag_name = elem.tag
            if tag_name == "node":
                lat = float(elem.attrib["lat"])
                lon = float(elem.attrib["lon"])
                if b_south <= lat <= b_north and b_west <= lon <= b_east:
                    nid = elem.attrib["id"]
                    in_buf_nodes[nid] = (lat, lon)
                    if len(elem) > 0 and south <= lat <= north and west <= lon <= east:
                        ntags = {ch.attrib["k"]: ch.attrib["v"] for ch in elem if ch.tag == "tag"}
                        if any(k in ntags for k in POI_RELEVANT_TAG_KEYS):
                            poi_rows.append(
                                {
                                    "osmid": f"node_{nid}",
                                    "lat": lat,
                                    "lon": lon,
                                    "name": ntags.get("name", ""),
                                    "name:en": ntags.get("name:en", ""),
                                    "amenity": ntags.get("amenity", ""),
                                    "healthcare": ntags.get("healthcare", ""),
                                    "office": ntags.get("office", ""),
                                    "shop": ntags.get("shop", ""),
                                    "building": ntags.get("building", ""),
                                    "railway": ntags.get("railway", ""),
                                }
                            )
                root.clear()

            elif tag_name == "way":
                nd_refs: list[str] = []
                wtags: dict[str, str] = {}
                for ch in elem:
                    if ch.tag == "nd":
                        nd_refs.append(ch.attrib["ref"])
                    elif ch.tag == "tag":
                        wtags[ch.attrib["k"]] = ch.attrib["v"]

                hw = wtags.get("highway")
                if (
                    hw is not None
                    and hw not in EXCLUDED_DRIVE_HIGHWAYS
                    and wtags.get("area") != "yes"
                    and wtags.get("access") != "private"
                    and wtags.get("motor_vehicle") != "no"
                    and wtags.get("motorcar") != "no"
                ):
                    valid_refs = [r for r in nd_refs if r in in_buf_nodes]
                    if len(valid_refs) >= 2:
                        # Keep way if at least one node falls inside the core dist_m bbox
                        has_core = any(
                            south <= in_buf_nodes[r][0] <= north and west <= in_buf_nodes[r][1] <= east
                            for r in valid_refs
                        )
                        if has_core:
                            needed_drive_nodes.update(valid_refs)
                            wid = elem.attrib["id"]
                            lines = [f'  <way id="{wid}" version="1">']
                            for r in valid_refs:
                                lines.append(f'    <nd ref="{r}"/>')
                            for k, v in wtags.items():
                                if k in DRIVE_KEEP_WAY_TAGS:
                                    lines.append(f"    <tag k={quoteattr(k)} v={quoteattr(v)}/>")
                            lines.append("  </way>")
                            drive_way_snippets.append("\n".join(lines))

                if any(k in wtags for k in POI_RELEVANT_TAG_KEYS):
                    coords = [in_buf_nodes[r] for r in nd_refs if r in in_buf_nodes]
                    if coords:
                        # Exclude duplicate closing vertex when averaging polygon ring coordinates
                        pts = coords[:-1] if len(coords) > 2 and coords[0] == coords[-1] else coords
                        c_lat = sum(p[0] for p in pts) / len(pts)
                        c_lon = sum(p[1] for p in pts) / len(pts)
                        if south <= c_lat <= north and west <= c_lon <= east:
                            wid = elem.attrib["id"]
                            poi_rows.append(
                                {
                                    "osmid": f"way_{wid}",
                                    "lat": c_lat,
                                    "lon": c_lon,
                                    "name": wtags.get("name", ""),
                                    "name:en": wtags.get("name:en", ""),
                                    "amenity": wtags.get("amenity", ""),
                                    "healthcare": wtags.get("healthcare", ""),
                                    "office": wtags.get("office", ""),
                                    "shop": wtags.get("shop", ""),
                                    "building": wtags.get("building", ""),
                                    "railway": wtags.get("railway", ""),
                                }
                            )
                root.clear()

            elif tag_name == "relation":
                # All nodes and ways precede relations in standard OSM XML
                root.clear()
                break

    out_xml_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_xml_path, "w", encoding="utf-8") as fxml:
        fxml.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        fxml.write('<osm version="0.6" generator="BBBike-OSM-Extract">\n')
        for nid in sorted(needed_drive_nodes, key=int):
            nlat, nlon = in_buf_nodes[nid]
            fxml.write(f'  <node id="{nid}" lat="{nlat:.7f}" lon="{nlon:.7f}" version="1"/>\n')
        for w_snip in drive_way_snippets:
            fxml.write(w_snip)
            fxml.write("\n")
        fxml.write("</osm>\n")

    raw_pois_df = pd.DataFrame(poi_rows)
    if not raw_pois_df.empty:
        raw_pois_df = raw_pois_df.drop_duplicates(subset=["osmid"]).reset_index(drop=True)
    dt = time.perf_counter() - t0
    print(
        f"[{city}] Extracted bbox={dist_m}m in {dt:.1f}s: "
        f"{len(drive_way_snippets)} drivable ways, {len(raw_pois_df)} raw OSM POI features."
    )
    return raw_pois_df


def load_city_osm_graph_and_raw_pois(
    city: str,
    center_lat: float,
    center_lon: float,
    initial_dist_m: int,
    fallback_speed_kmh: float,
    source: str,
) -> tuple[Any, pd.DataFrame, int]:
    """Build strongly connected drive graph (N in [6000, 35000]) and raw OSM POI table."""
    cache_dir = PROJECT_ROOT / "outputs" / "osm_http_cache"
    dist_m = int(initial_dist_m)

    if source == "bbbike":
        gz_path = ensure_bbbike_archive(city, cache_dir)
        raw_pois_df = pd.DataFrame()
        G = None
        for _ in range(6):
            bbox_xml_path = cache_dir / f"{city}_drive_{dist_m}m.osm"
            raw_pois_df = extract_bbox_drive_xml_and_pois(
                city=city,
                gz_path=gz_path,
                center_lat=center_lat,
                center_lon=center_lon,
                dist_m=dist_m,
                out_xml_path=bbox_xml_path,
            )
            G_raw = ox.graph_from_xml(bbox_xml_path, bidirectional=False, simplify=True, retain_all=True)
            G = ox.truncate.largest_component(G_raw, strongly=True)
            n_nodes = len(G.nodes)
            print(f"[{city}] Strongly connected drive nodes: N={n_nodes} (at dist={dist_m}m)")
            if n_nodes < 6200:
                dist_m += 1800
                print(f"[{city}] N={n_nodes} < 6200, expanding bbox radius to {dist_m}m ...")
                continue
            if n_nodes > 34500:
                dist_m = max(3500, dist_m - 1200)
                print(f"[{city}] N={n_nodes} > 34500, shrinking bbox radius to {dist_m}m ...")
                continue
            break
        assert G is not None
    else:
        ox.settings.use_cache = True
        ox.settings.cache_folder = str(cache_dir)
        ox.settings.requests_timeout = 180
        G = None
        for _ in range(5):
            if not OVERPASS_MIRRORS:
                raise ValueError("Set PRISMCI_OVERPASS_MIRRORS for optional Overpass downloads")
            for mirror in OVERPASS_MIRRORS:
                ox.settings.overpass_url = mirror
                try:
                    G_raw = ox.graph_from_point(
                        (center_lat, center_lon), dist=dist_m, network_type="drive", simplify=True
                    )
                    G = ox.truncate.largest_component(G_raw, strongly=True)
                    break
                except Exception as exc:  # noqa: BLE001
                    print(f"  [WARN] {mirror} failed: {exc}")
            if G is None:
                raise RuntimeError(f"All Overpass mirrors failed for {city}")
            if len(G.nodes) < 6200:
                dist_m += 1800
                continue
            if len(G.nodes) > 34500:
                dist_m = max(3500, dist_m - 1200)
                continue
            break
        tags_union: dict[str, Any] = {
            "amenity": True,
            "healthcare": True,
            "office": True,
            "shop": True,
            "railway": ["subway_entrance", "station"],
            "building": ["apartments", "residential", "house", "dormitory", "office", "commercial"],
        }
        gdf = ox.features_from_point((center_lat, center_lon), tags=tags_union, dist=dist_m)
        gdf_wgs = gdf.to_crs("EPSG:4326") if gdf.crs and str(gdf.crs) != "EPSG:4326" else gdf
        pts = gdf_wgs.geometry.representative_point()
        raw_pois_df = pd.DataFrame(
            {
                "osmid": [str(idx[-1]) if isinstance(idx, tuple) else str(idx) for idx in gdf_wgs.index],
                "lat": pts.y.to_numpy(dtype=np.float64),
                "lon": pts.x.to_numpy(dtype=np.float64),
                **{
                    col: [str(v) if pd.notna(v) else "" for v in gdf_wgs[col].tolist()]
                    if col in gdf_wgs.columns
                    else [""] * len(gdf_wgs)
                    for col in ["name", "name:en", *POI_RELEVANT_TAG_KEYS]
                },
            }
        )

    G = ox.routing.add_edge_speeds(G, fallback=float(fallback_speed_kmh))
    G = ox.routing.add_edge_travel_times(G)
    return G, raw_pois_df, dist_m


def _edge_has_major_highway(hw_attr: Any) -> bool:
    if isinstance(hw_attr, list):
        return any(str(x) in MAJOR_HIGHWAY_TYPES for x in hw_attr)
    return str(hw_attr) in MAJOR_HIGHWAY_TYPES


def _clean_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and np.isnan(val):
        return ""
    if isinstance(val, list):
        val = val[0] if val else ""
    s = str(val).strip()
    return "" if s.lower() in {"nan", "none", "<na>"} else s


def build_nodes_and_matrices(
    G: Any,
    crs_projected: str,
    walk_speed_mps: float,
) -> tuple[pd.DataFrame, pd.DataFrame, csr_matrix, csr_matrix, csr_matrix]:
    """Build contiguous `nodes.parquet` dataframe, `edges_drive.parquet`, and CSR travel-time matrices."""
    sorted_osmids = sorted(int(nid) for nid in G.nodes)
    n_nodes = len(sorted_osmids)
    osmid_to_idx = {osmid: idx for idx, osmid in enumerate(sorted_osmids)}

    transformer = Transformer.from_crs("EPSG:4326", crs_projected, always_xy=True)

    lats = np.empty(n_nodes, dtype=np.float64)
    lons = np.empty(n_nodes, dtype=np.float64)
    degrees = np.empty(n_nodes, dtype=np.int64)
    major_flags = np.zeros(n_nodes, dtype=bool)

    for idx, osmid in enumerate(sorted_osmids):
        nd = G.nodes[osmid]
        lats[idx] = float(nd["y"])
        lons[idx] = float(nd["x"])
        undir_neighbors = set(G.predecessors(osmid)) | set(G.successors(osmid))
        undir_neighbors.discard(osmid)
        sc = int(nd.get("street_count", 0) or 0)
        degrees[idx] = max(sc, len(undir_neighbors))

    x_utm, y_utm = transformer.transform(lons, lats)
    x_utm = np.asarray(x_utm, dtype=np.float64)
    y_utm = np.asarray(y_utm, dtype=np.float64)

    # Strictly nested H3 hierarchy from r9 -> r8 -> r7 -> r6 -> r5 -> r4
    h3_r9, h3_r8, h3_r7, h3_r6, h3_r5, h3_r4 = [], [], [], [], [], []
    for lat, lon in zip(lats, lons):
        c9 = h3.latlng_to_cell(float(lat), float(lon), 9)
        h3_r9.append(c9)
        h3_r8.append(h3.cell_to_parent(c9, 8))
        h3_r7.append(h3.cell_to_parent(c9, 7))
        h3_r6.append(h3.cell_to_parent(c9, 6))
        h3_r5.append(h3.cell_to_parent(c9, 5))
        h3_r4.append(h3.cell_to_parent(c9, 4))

    drive_min_sec: dict[tuple[int, int], float] = {}
    walk_min_sec: dict[tuple[int, int], float] = {}
    edge_records: list[dict[str, Any]] = []

    for u_osm, v_osm, _k, edata in G.edges(keys=True, data=True):
        u_idx = osmid_to_idx[int(u_osm)]
        v_idx = osmid_to_idx[int(v_osm)]
        if u_idx == v_idx:
            continue

        length_m = max(float(edata.get("length", 5.0) or 5.0), 1.0)
        speed_kph = max(float(edata.get("speed_kph", 35.0) or 35.0), 5.0)
        raw_tt = edata.get("travel_time")
        travel_sec = max(float(raw_tt if raw_tt is not None else (length_m / (speed_kph / 3.6))), 0.1)
        walk_sec = max(length_m / float(walk_speed_mps), 0.1)

        hw = edata.get("highway", "residential")
        if _edge_has_major_highway(hw):
            major_flags[u_idx] = True
            major_flags[v_idx] = True

        pair = (u_idx, v_idx)
        if pair not in drive_min_sec or travel_sec < drive_min_sec[pair]:
            drive_min_sec[pair] = travel_sec
            hw_str = hw[0] if isinstance(hw, list) and hw else str(hw)
            edge_records.append(
                {
                    "u_idx": u_idx,
                    "v_idx": v_idx,
                    "length_m": round(length_m, 2),
                    "speed_kph": round(speed_kph, 1),
                    "travel_time_sec": round(travel_sec, 3),
                    "highway": hw_str,
                }
            )

        for wp in ((u_idx, v_idx), (v_idx, u_idx)):
            if wp not in walk_min_sec or walk_sec < walk_min_sec[wp]:
                walk_min_sec[wp] = walk_sec

    d_rows = np.fromiter((p[0] for p in drive_min_sec), dtype=np.int32, count=len(drive_min_sec))
    d_cols = np.fromiter((p[1] for p in drive_min_sec), dtype=np.int32, count=len(drive_min_sec))
    d_vals = np.fromiter(drive_min_sec.values(), dtype=np.float64, count=len(drive_min_sec))
    W_drive = csr_matrix((d_vals, (d_rows, d_cols)), shape=(n_nodes, n_nodes), dtype=np.float64)
    W_drive_rev = W_drive.T.tocsr()

    w_rows = np.fromiter((p[0] for p in walk_min_sec), dtype=np.int32, count=len(walk_min_sec))
    w_cols = np.fromiter((p[1] for p in walk_min_sec), dtype=np.int32, count=len(walk_min_sec))
    w_vals = np.fromiter(walk_min_sec.values(), dtype=np.float64, count=len(walk_min_sec))
    W_walk = csr_matrix((w_vals, (w_rows, w_cols)), shape=(n_nodes, n_nodes), dtype=np.float64)

    nodes_df = pd.DataFrame(
        {
            "node_idx": np.arange(n_nodes, dtype=np.int64),
            "osmid": np.asarray(sorted_osmids, dtype=np.int64),
            "lat": lats,
            "lon": lons,
            "x_utm": x_utm,
            "y_utm": y_utm,
            "h3_r9": h3_r9,
            "h3_r8": h3_r8,
            "h3_r7": h3_r7,
            "h3_r6": h3_r6,
            "h3_r5": h3_r5,
            "h3_r4": h3_r4,
            "street_degree": degrees,
            "is_major_road": major_flags,
        }
    )

    edges_df = (
        pd.DataFrame(edge_records)
        .sort_values("travel_time_sec")
        .drop_duplicates(subset=["u_idx", "v_idx"], keep="first")
        .reset_index(drop=True)
    )
    return nodes_df, edges_df, W_drive, W_drive_rev, W_walk


def _stratified_sample_df(df: pd.DataFrame, max_items: int, rng: np.random.Generator) -> pd.DataFrame:
    """Spatially stratified sampling across `h3_r7` cells to maintain uniform urban coverage."""
    if len(df) <= max_items:
        return df.reset_index(drop=True)
    df_shuffled = df.iloc[rng.permutation(len(df))].copy()
    df_shuffled["_rank_in_cell"] = df_shuffled.groupby("h3_r7").cumcount()
    df_sorted = df_shuffled.sort_values(["_rank_in_cell", "osmid"]).head(max_items)
    return df_sorted.drop(columns=["_rank_in_cell"]).reset_index(drop=True)


def _synthesize_dining_reviews(
    name: str,
    cuisine: str,
    dietary_tags: list[str],
    noise_level: str,
    rng: np.random.Generator,
) -> list[str]:
    tag_phrases = {
        "low_sodium": "genuinely low-sodium seasoning and light broths",
        "diabetic_friendly": "balanced whole-grain options and sugar-free sauces",
        "vegetarian": "fresh plant-based mains and seasonal greens",
        "halal": "certified halal meats and clean preparation",
        "gluten_free": "dedicated gluten-free menu items",
    }
    noise_phrases = {
        "quiet": "Calm, quiet dining room where you can relax without background clamor.",
        "moderate": "Comfortable neighborhood vibe with moderate conversation levels.",
        "lively": "Bustling, energetic dining hall—great crowd but quite lively at peak hours.",
    }
    chosen_tag_desc = (
        ", ".join(tag_phrases[t] for t in dietary_tags if t in tag_phrases)
        if dietary_tags
        else "classic house specialties and generous portions"
    )
    r1 = f"Enjoyed the {cuisine} dishes at {name}; {chosen_tag_desc}."
    r2 = noise_phrases.get(noise_level, "Consistent service and convenient street access.")
    service_pool = [
        "Quick table seating and attentive staff.",
        "Clean tables, accurate reservation timing, easy curb drop-off nearby.",
        "Solid weekday meal spot with transparent menu labeling.",
    ]
    r3 = str(rng.choice(service_pool))
    return [r1, r2, r3]


def structure_city_pois_and_priors(
    city: str,
    raw_all: pd.DataFrame,
    crs_projected: str,
    nodes_df: pd.DataFrame,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Bind real OSM POIs to road nodes (<=250m), compute `b0_prior.npy`, and map 6 standard categories."""
    city_seed = seed + int(hashlib.md5(city.encode("utf-8")).hexdigest()[:6], 16)
    rng = np.random.default_rng(city_seed)
    city_code = CITY_CODE_MAP[city]

    transformer = Transformer.from_crs("EPSG:4326", crs_projected, always_xy=True)
    px, py = transformer.transform(raw_all["lon"].to_numpy(), raw_all["lat"].to_numpy())
    raw_all = raw_all.copy()
    raw_all["x_utm"] = np.asarray(px, dtype=np.float64)
    raw_all["y_utm"] = np.asarray(py, dtype=np.float64)

    node_xy = np.column_stack(
        [nodes_df["x_utm"].to_numpy(dtype=np.float64), nodes_df["y_utm"].to_numpy(dtype=np.float64)]
    )
    node_kdtree = cKDTree(node_xy)
    dists_m, nearest_idxs = node_kdtree.query(
        np.column_stack([raw_all["x_utm"].to_numpy(), raw_all["y_utm"].to_numpy()]), k=1
    )
    raw_all["node_idx"] = nearest_idxs.astype(np.int64)
    raw_all["dist_to_node_m"] = dists_m.astype(np.float64)

    raw_valid = raw_all.loc[raw_all["dist_to_node_m"] <= 250.0].copy().reset_index(drop=True)
    print(f"[{city}] Valid OSM features within 250m of road network: {len(raw_valid)}")

    h3_r9_list, h3_r8_list, h3_r7_list, h3_r6_list, h3_r5_list = [], [], [], [], []
    for lat, lon in zip(raw_valid["lat"].to_numpy(), raw_valid["lon"].to_numpy()):
        c9 = h3.latlng_to_cell(float(lat), float(lon), 9)
        h3_r9_list.append(c9)
        h3_r8_list.append(h3.cell_to_parent(c9, 8))
        h3_r7_list.append(h3.cell_to_parent(c9, 7))
        h3_r6_list.append(h3.cell_to_parent(c9, 6))
        h3_r5_list.append(h3.cell_to_parent(c9, 5))
    raw_valid["h3_r9"] = h3_r9_list
    raw_valid["h3_r8"] = h3_r8_list
    raw_valid["h3_r7"] = h3_r7_list
    raw_valid["h3_r6"] = h3_r6_list
    raw_valid["h3_r5"] = h3_r5_list

    # Precompute d_POI(v): number of public active POIs within 150m of each road node v (Eq. 5)
    active_mask = (raw_valid["amenity"] != "") | (raw_valid["shop"] != "") | (raw_valid["office"] != "")
    active_xy = raw_valid.loc[active_mask, ["x_utm", "y_utm"]].to_numpy(dtype=np.float64)
    if len(active_xy) < 500:
        active_xy = raw_valid[["x_utm", "y_utm"]].to_numpy(dtype=np.float64)
    poi_kdtree = cKDTree(active_xy)
    d_poi_counts = np.asarray(
        poi_kdtree.query_ball_point(node_xy, r=150.0, return_length=True), dtype=np.int64
    )
    nodes_df["poi_density_150m"] = d_poi_counts

    alpha_0 = 0.1
    prior_weights = d_poi_counts.astype(np.float64) + alpha_0
    b0_prior = prior_weights / float(prior_weights.sum())

    used_osmids: set[str] = set()
    final_records: list[dict[str, Any]] = []

    def _display_name(row: pd.Series, fallback_prefix: str, seq_num: int) -> str:
        nm_en = _clean_str(row.get("name:en", ""))
        nm = _clean_str(row.get("name", ""))
        if nm_en and nm and nm_en != nm:
            return f"{nm_en} ({nm})"
        if nm_en:
            return nm_en
        if nm:
            return nm
        return f"{city_code} {fallback_prefix} #{seq_num:03d}"

    # 1) medical_sensitive
    med_mask = (
        raw_valid["amenity"].isin(["hospital", "clinic", "doctors", "dentist"])
        | (
            (raw_valid["healthcare"] != "")
            & (~raw_valid["healthcare"].isin(["pharmacy", "optometrist"]))
        )
    )
    med_pool = _stratified_sample_df(raw_valid.loc[med_mask], max_items=160, rng=rng)
    for i, row in med_pool.iterrows():
        used_osmids.add(str(row["osmid"]))
        spec = MEDICAL_SUBTYPES[int(rng.integers(0, len(MEDICAL_SUBTYPES)))]
        base_nm = _display_name(row, spec, i + 1)
        label_nm = (
            base_nm
            if any(k in base_nm.lower() for k in ["clinic", "hospital", "center", "院", "诊"])
            else f"{base_nm} - {spec}"
        )
        final_records.append(
            {
                "poi_id": f"{city_code}_MED_{i + 1:04d}",
                "city": city,
                "osmid": str(row["osmid"]),
                "name": label_nm,
                "category": "medical_sensitive",
                "subtype": spec,
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
                "x_utm": float(row["x_utm"]),
                "y_utm": float(row["y_utm"]),
                "node_idx": int(row["node_idx"]),
                "dist_to_node_m": round(float(row["dist_to_node_m"]), 2),
                "h3_r9": str(row["h3_r9"]),
                "h3_r8": str(row["h3_r8"]),
                "h3_r7": str(row["h3_r7"]),
                "h3_r6": str(row["h3_r6"]),
                "h3_r5": str(row["h3_r5"]),
                "open_hour": 8,
                "close_hour": 18,
                "open_time": "08:00",
                "close_time": "18:00",
                "cuisine": "",
                "dietary_tags": "[]",
                "noise_level": "",
                "price_per_person": 0.0,
                "rating": round(float(rng.uniform(4.1, 4.9)), 1),
                "reviews": "[]",
                "booking_notice": "",
            }
        )

    # 2) legal_finance_sensitive
    leg_strict_mask = (~raw_valid["osmid"].isin(used_osmids)) & (
        raw_valid["office"].isin(
            [
                "lawyer",
                "accountant",
                "tax_advisor",
                "financial",
                "financial_advisor",
                "notary",
                "consulting",
                "insurance",
            ]
        )
        | raw_valid["amenity"].isin(["courthouse", "townhall"])
    )
    leg_pool = raw_valid.loc[leg_strict_mask]
    if len(leg_pool) < 110:
        leg_fallback_mask = (
            (~raw_valid["osmid"].isin(used_osmids))
            & (~raw_valid["osmid"].isin(set(leg_pool["osmid"])))
            & ((raw_valid["office"] != "") | (raw_valid["building"] == "office"))
        )
        needed = 130 - len(leg_pool)
        extra_leg = _stratified_sample_df(
            raw_valid.loc[leg_fallback_mask], max_items=max(needed, 60), rng=rng
        )
        leg_pool = pd.concat([leg_pool, extra_leg], ignore_index=True)
    leg_pool = _stratified_sample_df(leg_pool, max_items=140, rng=rng)

    for i, row in leg_pool.iterrows():
        used_osmids.add(str(row["osmid"]))
        spec = LEGAL_SUBTYPES[int(rng.integers(0, len(LEGAL_SUBTYPES)))]
        base_nm = _display_name(row, spec, i + 1)
        label_nm = f"{base_nm} ({spec})" if spec.split()[0].lower() not in base_nm.lower() else base_nm
        final_records.append(
            {
                "poi_id": f"{city_code}_LEG_{i + 1:04d}",
                "city": city,
                "osmid": str(row["osmid"]),
                "name": label_nm,
                "category": "legal_finance_sensitive",
                "subtype": spec,
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
                "x_utm": float(row["x_utm"]),
                "y_utm": float(row["y_utm"]),
                "node_idx": int(row["node_idx"]),
                "dist_to_node_m": round(float(row["dist_to_node_m"]), 2),
                "h3_r9": str(row["h3_r9"]),
                "h3_r8": str(row["h3_r8"]),
                "h3_r7": str(row["h3_r7"]),
                "h3_r6": str(row["h3_r6"]),
                "h3_r5": str(row["h3_r5"]),
                "open_hour": 9,
                "close_hour": 19,
                "open_time": "09:00",
                "close_time": "19:00",
                "cuisine": "",
                "dietary_tags": "[]",
                "noise_level": "",
                "price_per_person": 0.0,
                "rating": round(float(rng.uniform(4.2, 4.9)), 1),
                "reviews": "[]",
                "booking_notice": "",
            }
        )

    # 3) family_residential
    school_mask = (~raw_valid["osmid"].isin(used_osmids)) & raw_valid["amenity"].isin(
        ["school", "kindergarten", "childcare"]
    )
    res_mask = (~raw_valid["osmid"].isin(used_osmids)) & raw_valid["building"].isin(
        ["apartments", "residential", "house", "dormitory", "yes"]
    )
    # Prefer explicitly residential tags first before generic building=yes
    res_explicit = raw_valid.loc[
        (~raw_valid["osmid"].isin(used_osmids))
        & raw_valid["building"].isin(["apartments", "residential", "house", "dormitory"])
    ]
    if len(res_explicit) >= 220:
        res_candidates = res_explicit
    else:
        res_candidates = raw_valid.loc[res_mask]

    school_pool = _stratified_sample_df(raw_valid.loc[school_mask], max_items=100, rng=rng)
    res_pool = _stratified_sample_df(res_candidates, max_items=280, rng=rng)
    fam_pool = (
        pd.concat([res_pool, school_pool], ignore_index=True)
        .drop_duplicates(subset=["osmid"])
        .reset_index(drop=True)
    )

    for i, row in fam_pool.iterrows():
        used_osmids.add(str(row["osmid"]))
        is_school = row["amenity"] in {"school", "kindergarten", "childcare"}
        subtype = str(row["amenity"]) if is_school else "residential_apartment"
        fallback_lbl = "Elementary & Childcare Academy" if is_school else "Residential Apartment Complex"
        nm = _display_name(row, fallback_lbl, i + 1)
        final_records.append(
            {
                "poi_id": f"{city_code}_FAM_{i + 1:04d}",
                "city": city,
                "osmid": str(row["osmid"]),
                "name": nm,
                "category": "family_residential",
                "subtype": subtype,
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
                "x_utm": float(row["x_utm"]),
                "y_utm": float(row["y_utm"]),
                "node_idx": int(row["node_idx"]),
                "dist_to_node_m": round(float(row["dist_to_node_m"]), 2),
                "h3_r9": str(row["h3_r9"]),
                "h3_r8": str(row["h3_r8"]),
                "h3_r7": str(row["h3_r7"]),
                "h3_r6": str(row["h3_r6"]),
                "h3_r5": str(row["h3_r5"]),
                "open_hour": 7 if is_school else 0,
                "close_hour": 18 if is_school else 24,
                "open_time": "07:30" if is_school else "00:00",
                "close_time": "18:00" if is_school else "23:59",
                "cuisine": "",
                "dietary_tags": "[]",
                "noise_level": "",
                "price_per_person": 0.0,
                "rating": 4.5,
                "reviews": "[]",
                "booking_notice": "",
            }
        )

    # 4) errand_service
    pharm_mask = (~raw_valid["osmid"].isin(used_osmids)) & (
        (raw_valid["amenity"] == "pharmacy")
        | (raw_valid["healthcare"] == "pharmacy")
        | raw_valid["shop"].isin(["chemist", "medical_supply"])
    )
    other_err_mask = (
        (~raw_valid["osmid"].isin(used_osmids))
        & (~pharm_mask)
        & (
            raw_valid["amenity"].isin(["bank", "post_office"])
            | raw_valid["shop"].isin(["dry_cleaning", "laundry", "optician", "convenience"])
        )
    )
    pharm_pool = _stratified_sample_df(raw_valid.loc[pharm_mask], max_items=180, rng=rng)
    other_err_pool = _stratified_sample_df(raw_valid.loc[other_err_mask], max_items=160, rng=rng)
    err_pool = (
        pd.concat([pharm_pool, other_err_pool], ignore_index=True)
        .drop_duplicates(subset=["osmid"])
        .reset_index(drop=True)
    )

    err_hours_templates = [
        (8, 21, "08:00", "21:00"),
        (8, 22, "08:30", "22:00"),
        (9, 20, "09:00", "20:00"),
        (7, 23, "07:30", "23:00"),
        (9, 15, "09:00", "15:00"),
    ]
    # If a city has fewer than 110 OSM-tagged pharmacies, assign pharmacy subtype to convenience/chemist subset
    n_explicit_pharm = int(
        (
            (err_pool["amenity"] == "pharmacy")
            | (err_pool["healthcare"] == "pharmacy")
            | err_pool["shop"].isin(["chemist", "medical_supply"])
        ).sum()
    )
    for i, row in err_pool.iterrows():
        used_osmids.add(str(row["osmid"]))
        if (
            row["amenity"] == "pharmacy"
            or row["healthcare"] == "pharmacy"
            or row["shop"] in {"chemist", "medical_supply"}
            or (n_explicit_pharm < 110 and row["shop"] == "convenience" and (i % 2 == 0))
        ):
            subtype = "pharmacy"
            fb = "Community Prescription Pharmacy"
        elif row["amenity"] in {"bank", "post_office"}:
            subtype = str(row["amenity"])
            fb = "Branch Service Counter"
        elif row["shop"] in {"dry_cleaning", "laundry"}:
            subtype = "dry_cleaning"
            fb = "Express Dry Cleaning"
        else:
            subtype = "optician"
            fb = "Optical & Errand Center"

        oh, ch, ot, ct = err_hours_templates[
            int(rng.choice(len(err_hours_templates), p=[0.3, 0.25, 0.2, 0.1, 0.15]))
        ]
        nm = _display_name(row, fb, i + 1)
        if subtype == "pharmacy" and "pharm" not in nm.lower() and "药" not in nm:
            nm = f"{nm} Pharmacy"

        final_records.append(
            {
                "poi_id": f"{city_code}_ERR_{i + 1:04d}",
                "city": city,
                "osmid": str(row["osmid"]),
                "name": nm,
                "category": "errand_service",
                "subtype": subtype,
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
                "x_utm": float(row["x_utm"]),
                "y_utm": float(row["y_utm"]),
                "node_idx": int(row["node_idx"]),
                "dist_to_node_m": round(float(row["dist_to_node_m"]), 2),
                "h3_r9": str(row["h3_r9"]),
                "h3_r8": str(row["h3_r8"]),
                "h3_r7": str(row["h3_r7"]),
                "h3_r6": str(row["h3_r6"]),
                "h3_r5": str(row["h3_r5"]),
                "open_hour": oh,
                "close_hour": ch,
                "open_time": ot,
                "close_time": ct,
                "cuisine": "",
                "dietary_tags": "[]",
                "noise_level": "",
                "price_per_person": 0.0,
                "rating": round(float(rng.uniform(4.0, 4.9)), 1),
                "reviews": json.dumps(
                    ["Fast prescription counter and helpful pharmacist."], ensure_ascii=False
                )
                if subtype == "pharmacy"
                else json.dumps(["Convenient service counter with short queue."], ensure_ascii=False),
                "booking_notice": "",
            }
        )

    # 5) dining_restaurant
    din_mask = (~raw_valid["osmid"].isin(used_osmids)) & raw_valid["amenity"].isin(["restaurant", "cafe"])
    din_pool = _stratified_sample_df(raw_valid.loc[din_mask], max_items=560, rng=rng)

    cuisines = CITY_CUISINES[city]
    dietary_tag_combos: list[list[str]] = [
        ["low_sodium", "diabetic_friendly"],
        ["low_sodium"],
        ["diabetic_friendly", "vegetarian"],
        ["vegetarian", "low_sodium"],
        ["vegetarian"],
        ["halal"],
        ["halal", "low_sodium"],
        [],
        [],
    ]
    dining_hours_templates = [
        (10, 22, "10:30", "22:00"),
        (10, 21, "10:00", "21:30"),
        (11, 22, "11:00", "22:30"),
        (17, 23, "17:30", "23:00"),
        (8, 14, "08:00", "14:30"),
    ]
    noise_choices = ["quiet", "moderate", "lively"]

    for i, row in din_pool.iterrows():
        used_osmids.add(str(row["osmid"]))
        subtype = "cafe" if row["amenity"] == "cafe" else "restaurant"
        cuisine = str(rng.choice(cuisines))
        d_tags = list(dietary_tag_combos[int(rng.integers(0, len(dietary_tag_combos)))])
        noise = str(rng.choice(noise_choices, p=[0.42, 0.35, 0.23]))
        oh, ch, ot, ct = dining_hours_templates[
            int(rng.choice(len(dining_hours_templates), p=[0.30, 0.25, 0.20, 0.15, 0.10]))
        ]
        price = round(float(rng.uniform(16.0, 78.0)), 1)
        rating = round(float(rng.uniform(3.9, 4.9)), 1)
        nm = _display_name(row, f"{cuisine.split()[0]} Kitchen", i + 1)
        reviews = _synthesize_dining_reviews(nm, cuisine, d_tags, noise, rng)

        final_records.append(
            {
                "poi_id": f"{city_code}_DIN_{i + 1:04d}",
                "city": city,
                "osmid": str(row["osmid"]),
                "name": nm,
                "category": "dining_restaurant",
                "subtype": subtype,
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
                "x_utm": float(row["x_utm"]),
                "y_utm": float(row["y_utm"]),
                "node_idx": int(row["node_idx"]),
                "dist_to_node_m": round(float(row["dist_to_node_m"]), 2),
                "h3_r9": str(row["h3_r9"]),
                "h3_r8": str(row["h3_r8"]),
                "h3_r7": str(row["h3_r7"]),
                "h3_r6": str(row["h3_r6"]),
                "h3_r5": str(row["h3_r5"]),
                "open_hour": oh,
                "close_hour": ch,
                "open_time": ot,
                "close_time": ct,
                "cuisine": cuisine,
                "dietary_tags": json.dumps(d_tags, ensure_ascii=False),
                "noise_level": noise,
                "price_per_person": price,
                "rating": rating,
                "reviews": json.dumps(reviews, ensure_ascii=False),
                "booking_notice": "Reservations held for 15 minutes past scheduled seating time.",
            }
        )

    # Sensitive node mask
    n_nodes = len(nodes_df)
    mask_sensitive_nodes = np.zeros(n_nodes, dtype=bool)
    sens_xy_list: list[tuple[float, float]] = []
    for rec in final_records:
        if rec["category"] in {"medical_sensitive", "legal_finance_sensitive"}:
            mask_sensitive_nodes[int(rec["node_idx"])] = True
            sens_xy_list.append((float(rec["x_utm"]), float(rec["y_utm"])))
    nodes_df["is_sensitive_node"] = mask_sensitive_nodes

    # 6) public_staging_candidate (>= 80m from sensitive nodes)
    sens_tree = cKDTree(np.asarray(sens_xy_list, dtype=np.float64))

    transit_mall_mask = (~raw_valid["osmid"].isin(used_osmids)) & (
        raw_valid["railway"].isin(["subway_entrance", "station"])
        | raw_valid["shop"].isin(["mall", "department_store"])
    )
    tm_df = raw_valid.loc[transit_mall_mask].copy()
    if not tm_df.empty:
        d_sens, _ = sens_tree.query(tm_df[["x_utm", "y_utm"]].to_numpy(dtype=np.float64), k=1)
        tm_df = tm_df.loc[d_sens >= 80.0].reset_index(drop=True)
    tm_df = _stratified_sample_df(tm_df, max_items=180, rng=rng)

    d_node_sens, _ = sens_tree.query(node_xy, k=1)
    cand_inter_mask = (
        (nodes_df["street_degree"].to_numpy() >= 3)
        & nodes_df["is_major_road"].to_numpy()
        & (d_node_sens >= 80.0)
        & (~mask_sensitive_nodes)
    )
    inter_nodes = nodes_df.loc[cand_inter_mask].copy()
    if len(inter_nodes) > 350:
        inter_shuffled = inter_nodes.iloc[rng.permutation(len(inter_nodes))].copy()
        inter_shuffled["_rk"] = inter_shuffled.groupby("h3_r8").cumcount()
        inter_nodes = inter_shuffled.sort_values(
            ["_rk", "poi_density_150m"], ascending=[True, False]
        ).head(350)
        inter_nodes = inter_nodes.drop(columns=["_rk"]).reset_index(drop=True)

    public_staging_node_mask = np.zeros(n_nodes, dtype=bool)
    stg_counter = 0

    for _, row in tm_df.iterrows():
        n_idx = int(row["node_idx"])
        if d_node_sens[n_idx] < 80.0 or public_staging_node_mask[n_idx]:
            continue
        stg_counter += 1
        public_staging_node_mask[n_idx] = True
        is_sub = row["railway"] in {"subway_entrance", "station"}
        sub_t = "subway_entrance" if is_sub else "shopping_mall_gate"
        fb = "Metro Exit Plaza" if is_sub else "Commercial Mall Main Drop-off"
        final_records.append(
            {
                "poi_id": f"{city_code}_STG_{stg_counter:04d}",
                "city": city,
                "osmid": str(row["osmid"]),
                "name": _display_name(row, fb, stg_counter),
                "category": "public_staging_candidate",
                "subtype": sub_t,
                "lat": float(nodes_df.loc[n_idx, "lat"]),
                "lon": float(nodes_df.loc[n_idx, "lon"]),
                "x_utm": float(nodes_df.loc[n_idx, "x_utm"]),
                "y_utm": float(nodes_df.loc[n_idx, "y_utm"]),
                "node_idx": n_idx,
                "dist_to_node_m": 0.0,
                "h3_r9": str(nodes_df.loc[n_idx, "h3_r9"]),
                "h3_r8": str(nodes_df.loc[n_idx, "h3_r8"]),
                "h3_r7": str(nodes_df.loc[n_idx, "h3_r7"]),
                "h3_r6": str(nodes_df.loc[n_idx, "h3_r6"]),
                "h3_r5": str(nodes_df.loc[n_idx, "h3_r5"]),
                "open_hour": 0,
                "close_hour": 24,
                "open_time": "00:00",
                "close_time": "23:59",
                "cuisine": "",
                "dietary_tags": "[]",
                "noise_level": "",
                "price_per_person": 0.0,
                "rating": 4.5,
                "reviews": "[]",
                "booking_notice": "",
            }
        )

    for _, nrow in inter_nodes.iterrows():
        n_idx = int(nrow["node_idx"])
        if public_staging_node_mask[n_idx]:
            continue
        stg_counter += 1
        public_staging_node_mask[n_idx] = True
        final_records.append(
            {
                "poi_id": f"{city_code}_STG_{stg_counter:04d}",
                "city": city,
                "osmid": f"node_{int(nrow['osmid'])}",
                "name": f"{city_code} Arterial Curbside Plaza #{stg_counter:03d}",
                "category": "public_staging_candidate",
                "subtype": "major_intersection",
                "lat": float(nrow["lat"]),
                "lon": float(nrow["lon"]),
                "x_utm": float(nrow["x_utm"]),
                "y_utm": float(nrow["y_utm"]),
                "node_idx": n_idx,
                "dist_to_node_m": 0.0,
                "h3_r9": str(nrow["h3_r9"]),
                "h3_r8": str(nrow["h3_r8"]),
                "h3_r7": str(nrow["h3_r7"]),
                "h3_r6": str(nrow["h3_r6"]),
                "h3_r5": str(nrow["h3_r5"]),
                "open_hour": 0,
                "close_hour": 24,
                "open_time": "00:00",
                "close_time": "23:59",
                "cuisine": "",
                "dietary_tags": "[]",
                "noise_level": "",
                "price_per_person": 0.0,
                "rating": 4.5,
                "reviews": "[]",
                "booking_notice": "",
            }
        )

    nodes_df["is_public_staging"] = public_staging_node_mask
    pois_df = pd.DataFrame(final_records)
    return pois_df, b0_prior, mask_sensitive_nodes


def build_single_city(
    city: str,
    city_cfg: dict[str, Any],
    mobility_cfg: dict[str, Any],
    seed: int,
    source: str,
) -> dict[str, Any]:
    """End-to-end Phase 1 build pipeline for one city."""
    t0 = time.perf_counter()
    center_lat = float(city_cfg["center_lat"])
    center_lon = float(city_cfg["center_lon"])
    dist_m = int(city_cfg["dist_meters"])
    crs_proj = str(city_cfg["crs_projected"])
    walk_mps = float(mobility_cfg.get("default_walk_speed_mps", 1.25))
    fallback_kmh = float(mobility_cfg.get("fallback_drive_speed_kmh", 35.0))

    G, raw_pois_df, effective_dist_m = load_city_osm_graph_and_raw_pois(
        city=city,
        center_lat=center_lat,
        center_lon=center_lon,
        initial_dist_m=dist_m,
        fallback_speed_kmh=fallback_kmh,
        source=source,
    )

    nodes_df, edges_df, W_drive, W_drive_rev, W_walk = build_nodes_and_matrices(
        G=G,
        crs_projected=crs_proj,
        walk_speed_mps=walk_mps,
    )

    pois_df, b0_prior, mask_sensitive_nodes = structure_city_pois_and_priors(
        city=city,
        raw_all=raw_pois_df,
        crs_projected=crs_proj,
        nodes_df=nodes_df,
        seed=seed,
    )

    out_dir = PROJECT_ROOT / "data" / "road_networks" / city
    out_dir.mkdir(parents=True, exist_ok=True)
    pois_mirror_dir = PROJECT_ROOT / "data" / "pois"
    pois_mirror_dir.mkdir(parents=True, exist_ok=True)

    nodes_df.to_parquet(out_dir / "nodes.parquet", index=False)
    edges_df.to_parquet(out_dir / "edges_drive.parquet", index=False)
    pois_df.to_parquet(out_dir / "pois.parquet", index=False)
    pois_df.to_parquet(pois_mirror_dir / f"{city}_pois.parquet", index=False)

    save_npz(out_dir / "W_drive.npz", W_drive)
    save_npz(out_dir / "W_drive_rev.npz", W_drive_rev)
    save_npz(out_dir / "W_walk.npz", W_walk)
    np.save(out_dir / "b0_prior.npy", b0_prior)
    np.save(out_dir / "mask_sensitive_nodes.npy", mask_sensitive_nodes)

    elapsed_s = time.perf_counter() - t0
    cat_counts = pois_df["category"].value_counts().to_dict()
    summary = {
        "city": city,
        "source": source,
        "effective_dist_meters": effective_dist_m,
        "num_nodes": int(len(nodes_df)),
        "num_directed_edges": int(W_drive.nnz),
        "num_pois": int(len(pois_df)),
        "category_counts": {k: int(v) for k, v in cat_counts.items()},
        "b0_sensitive_mass": round(float(b0_prior[mask_sensitive_nodes].sum()), 4),
        "elapsed_sec": round(elapsed_s, 1),
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[{city}] Completed in {elapsed_s:.1f}s -> {json.dumps(summary, ensure_ascii=False)}\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Phase 1 three-city road networks and POIs")
    parser.add_argument(
        "--cities",
        nargs="*",
        default=None,
        help="Optional subset of cities (default: all in configs/default_config.yaml)",
    )
    parser.add_argument(
        "--source",
        choices=["bbbike", "overpass"],
        default="bbbike",
        help="OSM data source ('bbbike' official city extracts or 'overpass' live API)",
    )
    parser.add_argument("--force", action="store_true", help="Rebuild even if city artifacts exist")
    args = parser.parse_args()

    cfg = load_project_config()
    seed = int(cfg.get("project", {}).get("seed", 20261125))
    cities_cfg = cfg.get("cities", {})
    mobility_cfg = cfg.get("mobility_params", {})

    target_cities = args.cities if args.cities else list(cities_cfg.keys())
    summaries = []
    for city in target_cities:
        out_dir = PROJECT_ROOT / "data" / "road_networks" / city
        if not args.force and (out_dir / "nodes.parquet").exists() and (out_dir / "pois.parquet").exists():
            print(f"[{city}] Artifacts already exist in {out_dir}, skipping (use --force to rebuild).")
            continue
        summaries.append(build_single_city(city, cities_cfg[city], mobility_cfg, seed, args.source))

    print("=== Phase 1 Build Summary ===")
    print(json.dumps(summaries, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
