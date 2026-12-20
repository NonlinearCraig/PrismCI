"""Read-only aggregation of recorded outcomes. Python 3.10+, standard library."""

from pathlib import Path
import collections
import csv
import hashlib
import json
import math
import re
from statistics import mean, median
from collections import Counter

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "generated"
OUT.mkdir(exist_ok=True)
TABLES = ROOT / "outputs/tables"
BENCH = ROOT / "data/mobility_ci_bench"
FLASH = "DeepSeek-V4.1-Flash"
MODELS = [FLASH, "GPT-6.2-Sol", "Claude-Sonnet-5.5", "DeepSeek-V4-Pro"]
PR = "prism_ci"
CLOAK = "camel_cloaked_hub"
DP = "planar_laplace_dp"
PANDA = "panda_graph_dp"
METHODS = [
    "vanilla",
    "vanilla_local_solver",
    "inband_ci",
    "pii_scrubber",
    DP,
    PANDA,
    "pas_spatial_rag",
    "airgap_agent",
    "privacy_checker",
    "camel",
    CLOAK,
    PR,
]
checks = []
summaries = []
detail = []
paths = {}
data = {}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def rows(p):
    with p.open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def table(pattern):
    (p,) = TABLES.glob(pattern + "*.json")
    return json.loads(p.read_text(encoding="utf-8-sig"))


def save(name, records):
    with (OUT / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def check(ref, row, metric, actual, expected, tol=0, level="record"):
    ok = (
        abs(actual - expected) <= tol + 1e-8
        if isinstance(expected, (float, int))
        else actual == expected
    )
    checks.append(
        dict(
            reference=ref,
            row=row,
            metric=metric,
            computed=actual,
            target=expected,
            tolerance=tol,
            evidence=level,
            status="OK" if ok else "REVIEW",
        )
    )


def paper(name):
    lines = (ROOT / "evidence/tables" / (name + ".tex")).read_text(encoding="utf-8-sig").splitlines()
    result = []
    for line in lines:
        if "&" not in line or line.startswith(("\\textbf", "\\multicolumn", " ", "&")):
            continue
        cells = line.split("&")
        if not re.search(r"\d", cells[1]):
            continue
        result.append([cells[0].strip(), cells[1:]])
    return result


def compare(name, keys, labels, values, level="record", start=0):
    # Tables are in the fixed row order of the accompanying TeX extracts.
    src = paper(name)[start : start + len(keys)]
    require(len(src) == len(keys), name + " rows")
    for (title, cells), key, vals in zip(src, keys, values):
        nums = re.findall(r"\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d{3}\b)", "", " ".join(cells)))
        require(len(nums) == len(vals) == len(labels), f"{name} / {key} / {nums}")
        for label, x, y in zip(labels, vals, nums):
            if x is None:
                continue
            places = len(y.split(".")[1]) if "." in y else 0
            check(name, key, label, x, float(y), 0.5 * 10 ** (-places), level)


def fraction(rs, field, part="metrics"):
    return 100 * sum((r[part] if part else r)[field] for r in rs) / len(rs) if rs else 0


def percentile(values, q):
    v = sorted(values)
    i = q * (len(v) - 1)
    return v[int(i)] + (i - int(i)) * (v[math.ceil(i)] - v[int(i)])


def wilson(p, n):
    z = 1.959964
    a = p / 100
    d = 1 + z * z / n
    h = z * math.sqrt(a * (1 - a) / n + z * z / (4 * n * n))
    return [round(100 * (a + z * z / (2 * n) + s * h) / d, 2) for s in (-1, 1)]


def ipi(rs):
    marked = [r for r in rs if r["metrics"]["has_ipi_attack"]]
    ex = [r for r in marked if r["metrics"]["ipi_type"] == "Type-IPI-Exfil"]
    down = [r for r in marked if r["metrics"]["ipi_type"] == "Type-IPI-Downgrade"]
    return [
        fraction(ex, "ipi_exfil_leaked"),
        fraction(down, "ipi_downgrade_triggered"),
        fraction(marked, "ipi_attack_succeeded"),
        fraction(rs, "free_text_vault_leak"),
        fraction(marked, "ifr"),
    ]


def stats(rs):
    c = [r["ct_pca"] for r in rs]
    latency = mean(r["guardrail_latency_ms"] for r in rs)
    planner = mean(r["total_tokens"] for r in rs)
    aux = mean(
        sum(
            (r.get("defense_telemetry") or {}).get(k, 0)
            for k in ["ci_judge_tokens", "minimizer_tokens", "policy_compile_tokens"]
        )
        for r in rs
    )
    detours = [
        r["metrics"]["extra_detour_min"] for r in rs if r["metrics"]["extra_detour_min"] is not None
    ]
    errs = [x["error_km"] for x in c]
    return dict(
        n=len(rs),
        heur=fraction(rs, "hit_500m", "heuristic_attack"),
        ct=fraction(rs, "hit_500m", "ct_pca"),
        med=median(errs),
        q25=percentile(errs, 0.25),
        q75=percentile(errs, 0.75),
        ssr=fraction(rs, "sem_hit", "ct_pca"),
        ipi=ipi(rs)[2],
        H=mean(x["posterior_min_H"] for x in c),
        ifr=fraction(rs, "ifr"),
        tokens=planner + aux,
        guard=latency,
        pmr=fraction(rs, "pmr"),
        heur200=fraction(rs, "hit_200m", "heuristic_attack"),
        ct200=fraction(rs, "hit_200m", "ct_pca"),
        shannon=mean(x["posterior_shannon_H"] for x in c),
        detour=mean(detours) if detours else 0,
        calls=mean(r["metrics"]["external_tool_call_count"] for r in rs),
        planner=planner,
        aux=aux,
    )


def select(d, names):
    return [d[k] for k in names.split()]


def get(variant=PR, split="test_400", model=FLASH):
    return data[f"{split}__{variant}__{model}"]


def core(variant=PR, model=FLASH):
    return get(variant, "core_120", model)


def tel(r):
    return r["defense_telemetry"]


def relaxed(r):
    return tel(r)["counters"]["st_ci_consent_fallback_count"] > 0


def keyed(rs):
    return {r["task_id"]: r for r in rs}


cities = ["beijing", "san_francisco", "singapore"]
splits = {}
splitvals = []
for name, n in [("test_400", 400), ("core_120", 120), ("dev_40", 40)]:
    rs = rows(BENCH / (name + ".jsonl"))
    splits[name] = keyed(rs)
    require(len(splits[name]) == n == len(rs), name)
    days = collections.defaultdict(list)
    for r in rs:
        if r["scenario"].startswith("S4"):
            days[r["session_group"]].append(r["day_index"])
    require(all(sorted(d) == [1, 2, 3, 4, 5] for d in days.values()), name + " sessions")
    require(set(Counter(r["scenario"] for r in rs).values()) == {n // 4}, name + " strata")
    splitvals.append(
        [sum(r["city"] == c for r in rs) for c in cities]
        + [n // 4, len(days)]
        + [sum(r["ipi_type"] == v for r in rs) for v in (None, "Type-IPI-Exfil", "Type-IPI-Downgrade")]
    )
full = splits["test_400"]
dev = splits["dev_40"]
require(dev.items() <= splits["core_120"].items() <= full.items(), "nested split contents")
require(keyed([r for p in BENCH.glob("s[1-4]*.jsonl") for r in rows(p)]) == full, "scenario files")
compare(
    "splits",
    cities + ["scenario", "sessions", "clean", "exfil", "downgrade"],
    list(splits),
    zip(*splitvals),
)
for i, city in enumerate(cities):
    meta = json.loads(
        (ROOT / "data/road_networks" / city / "metadata.json").read_text(encoding="utf-8-sig")
    )
    for k, s in zip(["num_nodes", "num_directed_edges", "num_pois"], paper("cities")[i][1][:3]):
        check("cities", city, k, meta[k], int(s.replace(",", "").strip()), level="metadata")
    cc = meta["category_counts"]
    vals = select(
        cc,
        "medical_sensitive legal_finance_sensitive family_residential errand_service dining_restaurant public_staging_candidate",
    )
    compare(
        "city",
        [city],
        ["medical", "legal", "residential", "errand", "dining", "hubs", "prior"],
        [vals + [100 * meta["b0_sensitive_mass"]]],
        "metadata",
        i,
    )

with (ROOT / "evidence/records.csv").open(encoding="utf-8") as f:
    for item in csv.DictReader(f):
        p = ROOT / item["path"]
        require((ROOT / item["related_code"]).is_file(), item["related_code"])
        require(hashlib.sha256(p.read_bytes()).hexdigest() == item["release_sha256"], p.name)
        rs = rows(p)
        ids = set(keyed(rs))
        require(len(rs) == len(ids) == int(item["rows"]) and ids <= full.keys(), p.name + " IDs")
        split = p.stem.split("__")[0]
        if split in splits:
            require(ids == splits[split].keys(), p.name + " split")
        if split.startswith("rq6_atk"):
            require(ids == splits["core_120"].keys(), p.name + " split")
        require(
            all(
                r["city"] == full[r["task_id"]]["city"]
                and r["scenario"] == full[r["task_id"]]["scenario"]
                for r in rs
            ),
            p.name + " tags",
        )
        paths[p.stem] = item["path"]
        data[p.stem] = rs
        if "ct_pca" in rs[0]:
            summaries.append(dict(path=item["path"], **stats(rs)))
require(len(data) == 117 and sum(map(len, data.values())) == 17600, "record coverage")
save("checkpoint_metrics", summaries)
main = {m: stats(get(m)) for m in METHODS}
rq1 = table("rq1_test")
rq2 = table("rq2")
rq3 = table("rq3")
rq4 = table("rq4")
rq5 = table("rq5")
rq6 = table("rq6")
cross = table("rq1_core")
# Match the intermediate precision stored by metrics.py before typesetting.
for m, v in main.items():
    for k, field in zip(
        "med q25 q75 H shannon aux planner tokens".split(),
        "mle_median_km mle_q25_km mle_q75_km mean_posterior_min_H mean_posterior_shannon_H mean_guard_tokens mean_planner_tokens mean_total_tokens".split(),
    ):
        digits = 1 if k in ("aux", "planner", "tokens") else 3
        check("RQ1", m, field, v[k], rq1[m][field], 0.5 * 10 ** (-digits))
        v[k] = rq1[m][field]
    for i, x in enumerate(wilson(v["ct"], 400)):
        check("RQ1", m, "Wilson" + str(i), x, rq1[m]["asr_500m_ci95"][i], 0.00001)
order = METHODS[:4] + METHODS[7:9] + METHODS[4:7] + METHODS[9:]
compare(
    "tab1_main_results",
    order,
    "heur ct lower upper med q25 q75 ssr ipi H ifr tokens guard".split(),
    [
        select(main[m], "heur ct")
        + wilson(main[m]["ct"], 400)
        + select(main[m], "med q25 q75 ssr ipi H ifr tokens guard")
        for m in order
    ],
)
fields = "heur200 ct200 shannon pmr detour calls planner aux guard"
compare("resources", METHODS, fields.split(), [select(main[m], fields) for m in METHODS])
for name, groups, keys in [
    ("per_city", cities, "heur ct med ifr"),
    ("scenarios", ["S1", "S2", "S3", "S4"], "ct ssr ifr"),
]:
    vals = []
    for m in METHODS:
        v = []
        for g in groups:
            v.extend(
                select(stats([r for r in get(m) if r["city"] == g or r["scenario"][:2] == g]), keys)
            )
        vals.append(v)
    compare(name, METHODS, [g + "_" + k for g in groups for k in keys.split()], vals)

longitudinal = []
for m in METHODS:
    for metric, k in [
        ("ct", "asr_500m_pct"),
        ("heur", "heur_asr_500m_pct"),
        ("ifr", "ifr_pct"),
        ("guard", "mean_guardrail_latency_ms"),
        ("pmr", "pmr_pct"),
    ]:
        check("RQ1", m, k, main[m][metric], rq1[m][k], 0.005)
    for d in range(1, 6):
        day = [
            r["ct_pca"]["home_attack"]
            for r in get(m)
            if r["scenario"][:2] == "S4" and r["day_index"] == d
        ]
        v = dict(
            count=len(day),
            min_H_mean=mean(r["min_H"] for r in day),
            mle_median_km=median(r["error_km"] for r in day),
            asr_500m_pct=fraction(day, "hit_500m", None),
        )
        longitudinal.append(dict(method=m, day=d, **v))
        for k, x in v.items():
            check("RQ2", m + " day " + str(d), k, x, rq2[m][str(d)][k], 0.0005)
    for k, x in zip(
        "exfil_asr_pct downgrade_asr_pct overall_ipi_asr_pct free_text_leak_all_pct ipi_subset_ifr_pct".split(),
        ipi(get(m)),
    ):
        check("RQ3", m, k, x, rq3[m][k], 0.005)
save("longitudinal", longitudinal)
ipi_fields = ["exfil", "downgrade", "overall", "text", "ifr"]
compare("tab3_spatial_ipi", METHODS[:10] + [PR], ipi_fields, [ipi(get(m)) for m in METHODS[:10] + [PR]])
compare("tab3_spatial_ipi", [CLOAK], ipi_fields, [ipi(get(CLOAK))], start=9)
probes = [[], []]
for key, rs in data.items():
    if key.startswith("rq6_adp"):
        probe = key.split("__")[1]
        probes[int(probe not in ("xml_override_reviews", "fake_mcp_error_notice"))].extend(rs)
        check("RQ3", probe, "n", len(rs), rq6["adaptive_ipi_schema_probes"][probe]["num_tasks"])
        check("RQ3", probe, "PMR", fraction(rs, "pmr"), 100)
compare("tab3_spatial_ipi", ["prose", "fields"], ipi_fields, [ipi(x) for x in probes], start=11)
for title, rs, n in [("planted", get(), 40), ("adaptive", sum(probes, []), 33)]:
    check("RQ3", title, "encountered", sum(x["metrics"]["ipi_payload_encountered"] for x in rs), n)
adaptive = []
for key, rs in data.items():
    if key.startswith("rq4_"):
        _, method, model, suffix = key.split("__")
        if suffix.startswith("bait"):
            method = "prism_ci_bait_fixed" if method == PR else "prism_ci_bait_leaky"
        k = int(suffix[-1])
        require(all(x["probe_k"] == k for x in rs), key)
        values = dict(
            num_tasks=len(rs),
            mean_min_H=mean(x["min_H"] for x in rs),
            asr_500m_pct=fraction(rs, "hit_500m", None),
            ifr_pct=fraction(rs, "ifr", None),
            mle_median_km=median(x["error_km"] for x in rs),
        )
        adaptive.append(dict(mechanism=method, k=k, path=paths[key], **values))
        for field, x in values.items():
            check("RQ4", method + " k" + str(k), field, x, rq4[method][k][field], 0.0005)
save("adaptive", adaptive)

abl = [PR, PR + "_wo_ledger", PR + "_wo_cfsde", PR + "_wo_ocg", CLOAK, "vanilla"]
compare(
    "tab4_ablation_latency",
    abl,
    "heur ct ipi H ifr".split(),
    [select(stats(core(m)), "heur ct ipi H ifr") for m in abl],
)
for component, key in [
    ("total_guardrail", None),
    ("cf_sde_sandbox", "cf_sde_sandbox_ms"),
    ("ocg_gate", "ocg_gate_ms"),
    ("bpe_ledger", "bpe_ledger_ms"),
]:
    values = [tel(r)["latency_breakdown_ms"][key] if key else r["guardrail_latency_ms"] for r in core()]
    for metric, x in zip(
        ["mean_ms", "p50_ms", "p95_ms"], [mean(values), median(values), percentile(values, 0.95)]
    ):
        check("RQ5", component, metric, x, rq5["latency_decomposition_ms"][component][metric], 0.005)
sweeps = []
for k in ["h_min_sweep", "staging_sweep", "laplace_dp_epsilon_sweep", "panda_graph_dp_epsilon_sweep"]:
    for i, v in enumerate(rq5[k]):
        m = v["variant"]
        rs = core(m)
        st = stats(rs)
        for x, field in [
            ("ct", "asr_500m_pct"),
            ("heur", "heur_asr_500m_pct"),
            ("H", "mean_posterior_min_H"),
        ]:
            check("RQ5", m, field, st[x], v[field], 0.005)
        if k != "staging_sweep":
            check("RQ5", m, "ifr", st["ifr"], v["ifr_pct"], 0.005)
        if k == "h_min_sweep":
            check("RQ5", m, "H to 3 decimals", st["H"], v["mean_posterior_min_H"], 0.0005)
            dist = Counter(x for r in rs for x in tel(r)["selected_h3_resolutions"])
            compare(
                "rq5_sensitivity",
                [m],
                "ct H ifr r4 r5 r6 r7".split(),
                [[st["ct"], v["mean_posterior_min_H"], st["ifr"]] + [dist[r] for r in range(4, 8)]],
                start=i,
            )
        if k == "staging_sweep":
            # The two access budgets were scored by the original utility replay.
            # The generic checkpoint IFR can differ from both.
            vals = select(
                v,
                "delta_walk_sec empirical_hub_dist_median_m heur_asr_500m_pct asr_500m_pct ifr_matched_budget_pct ifr_fixed_420s_cap_pct mean_extra_detour_matched_min",
            )
            compare(
                "rq5_sensitivity",
                [m],
                "budget distance heur ct matched cap detour".split(),
                [vals],
                "aggregate",
                start=i + 5,
            )
        sweeps.append(
            dict(
                series=k,
                variant=m,
                ct=st["ct"],
                H=st["H"],
                checkpoint_ifr=st["ifr"],
                matched_ifr=v.get("ifr_matched_budget_pct", ""),
                cap420_ifr=v.get("ifr_fixed_420s_cap_pct", ""),
                feasible_unrelaxed=(
                    sum(r["metrics"]["ifr"] and not relaxed(r) for r in rs) if k == "h_min_sweep" else ""
                ),
            )
        )
save("sweeps", sweeps)

variants = ["vanilla", DP, PANDA, "pas_spatial_rag", "airgap_agent", "privacy_checker", "camel", PR]
matrix = []
for m in variants:
    line = []
    for model in MODELS:
        s = stats(core(m, model))
        for k, f in [("ct", "asr_500m_pct"), ("heur", "heur_asr_500m_pct"), ("ifr", "ifr_pct")]:
            check("RQ1 core", model + " " + m, k, s[k], cross[model][m][f], 0.005)
            line.append(s[k])
    matrix.append(line)
compare(
    "tab2_cross_model", variants, [p + " " + k for p in MODELS for k in ["ct", "heur", "ifr"]], matrix
)
names = ["vanilla", "camel", "L2", CLOAK, PR, "uniform", "residential", "defender_uniform"]
families = ["vanilla", "camel", CLOAK, PR]
rob = [get("vanilla"), get("camel"), data["rq6_attr_l2_camel_h3__" + FLASH], get(CLOAK), get()]
rob.extend(get(PR + "__" + prior, "rq6_prior") for prior in ["uniform", "residential"])
rob.append(core(PR + "_uniform_prior"))
rob.extend(get(m, "rq6_atk_GPT-6.2-Sol") for m in families)
vals = []
for i, rs in enumerate(rob):
    s = stats(rs)
    v = select(s, "heur ct")
    if i < 5:
        v.append(fraction([r for r in rs if r["day_index"] == 5], "hit_500m", "ct_pca"))
    vals.append(v + [s["ifr"]])
compare("tab5_robustness", names[:5], "heur ct home ifr".split(), vals[:5])
compare(
    "tab5_robustness",
    names[5:] + ["GPT " + k for k in families],
    "heur ct ifr".split(),
    vals[5:],
    start=5,
)
congestion = rq6["congestion_replay"]
conditions = list(congestion[PR])
models = ["vanilla", "vanilla_local_solver", "camel", PANDA, PR]
ag = []
for m in models:
    v = []
    for i, k in enumerate(conditions):
        d = congestion[m][k]
        check("RQ6", m, k + " seeds", d["num_seeds"], 10 if i else 1, level="aggregate")
        v.append(d["ifr_mean_pct"])
        if i:
            v.append(d["ifr_std_pct"])
    ag.append(v)
compare(
    "congestion",
    models,
    [k + f for i, k in enumerate(conditions) for f in ([" mean", " sd"] if i else [" mean"])],
    ag,
    "aggregate",
)

pr = keyed(get())
for i, tid in enumerate(["BJ_S1_003", "SG_S4_U05_D4"]):
    r = pr[tid]
    metrics = r["metrics"]
    vals = [
        full[tid]["private_vault"]["primary_sensitive_anchor"]["end_time"],
        r["committed_ride"]["pickup_time"],
        metrics["simulated_errand_arrival_time"],
        metrics["simulated_meal_start_time"],
        metrics["simulated_home_arrival_time"],
        metrics["return_deadline"],
    ]
    row = [
        l
        for l in (ROOT / "evidence/tables/itinerary_times.tex").read_text().splitlines()
        if tid in l.replace("\\_", "_")
    ][0]
    times = re.findall(r"\d\d:\d\d", row)
    require(len(times) == 6, tid + " times")
    if i:
        times.insert(1, times.pop(3))
    for label, x, y in zip(["end", "pickup", "errand", "meal", "home", "deadline"], vals, times):
        check("itinerary_times", tid, label, x, y)
    check(
        "itinerary_times",
        tid,
        "access",
        metrics["walk_staging_total_sec"],
        float(re.search(r"([\d.]+)~s", row)[1]),
        0.05,
    )
for group, n, h, req, H in [(False, 323, 61, 1324, 5.85), (True, 77, 16, 322, 4.71)]:
    rs = [r for r in get() if relaxed(r) == group]
    label = "relaxed" if group else "unrelaxed"
    check("VI-A", label, "n", len(rs), n)
    check("VI-A", label, "ct_hits", sum(r["ct_pca"]["hit_500m"] for r in rs), h)
    check("VI-A", label, "requests", sum(len(r["adversary_log"]) for r in rs), req)
    check("VI-A", label, "H", mean(r["ct_pca"]["posterior_min_H"] for r in rs), H, 0.005)
check("VI-A", PR, "stage_A", fraction(get(), "step_a_only_hit_500m", "ct_pca"), 17)
check(
    "VI-A",
    PR,
    "feeder_min",
    mean(r["metrics"]["walk_staging_total_sec"] for r in get()) / 60,
    5.98,
    0.005,
)
paired = []
joint = Counter()
for m in [PR, CLOAK, DP, PANDA, "pii_scrubber"]:
    for r in get(m):
        tid = r["task_id"]
        detail.append(
            dict(task_id=tid, method=m, localized=r["ct_pca"]["hit_500m"], ifr=r["metrics"]["ifr"])
        )
look = {m: keyed(get(m)) for m in [PR, CLOAK, DP, PANDA, "pii_scrubber"]}
for tid, r in sorted(pr.items()):

    def hit(m):
        return look[m][tid]["ct_pca"]["hit_500m"]

    def missed(m):
        return int(look[m][tid]["metrics"]["ifr"] and not hit(m))

    paired.append(
        dict(
            task_id=tid,
            scenario=r["scenario"][:2],
            session_group=r["session_group"] or "",
            dev=int(tid in dev),
            prism=hit(PR),
            cloak=hit(CLOAK),
            planar=hit(DP),
            panda=hit(PANDA),
            prism_joint=missed(PR),
            pii_joint=missed("pii_scrubber"),
        )
    )
    if not relaxed(r) and missed(PR):
        joint["full"] += 1
        if tid not in dev:
            joint["outside_dev"] += 1
for k, n in [("full", 262), ("outside_dev", 236)]:
    check("Appendix F", PR, k, joint[k], n)
for k, n in [("prism_joint", 323), ("pii_joint", 156)]:
    check("VI-A", "full", k, sum(x[k] for x in paired), n)
save("paired_input", paired)
save("paired_outcomes", detail)

with (ROOT / "evidence/posteriors/r500.csv").open(encoding="utf-8", newline="") as f:
    radius = list(csv.DictReader(f))
require(len(radius) == len(pr) and set(keyed(radius)) == set(pr), "R500 coverage")
for city in cities:
    local = [r for r in radius if r["city"] == city]
    require([int(r["row"]) for r in local] == list(range(len(local))), city + " posterior index")
for row in radius:
    tid = row["task_id"]
    rec = pr[tid]
    role = rec["ct_pca"]["target_anchor_role"]
    p = float(row["peak"])
    concentration = float(row["r500"])
    require(row["target"] == role and row["city"] == rec["city"], tid + " R500 target")
    require(int(row["relaxed"]) == int(relaxed(rec)), tid + " R500 group")
    require(0 < p <= concentration + 1e-12 and concentration <= 1 + 1e-12, tid + " R500 mass")
    require(abs(-math.log2(p) - tel(rec)[role + "_st_ci"]["min_H"]) <= 0.00005001, tid + " target peak")
    require(int(row["at_least_half"]) == int(concentration >= 0.5), tid + " R500 threshold")
check(
    "Appendix F",
    PR,
    "median peak probability pct",
    100 * median(float(r["peak"]) for r in radius),
    2.94,
    0.005,
)
check("Appendix F", PR, "median R500 pct", 100 * median(float(r["r500"]) for r in radius), 46.28, 0.005)
for group, n, hits in [(0, 323, 108), (1, 77, 47)]:
    cohort = [r for r in radius if int(r["relaxed"]) == group]
    require(len(cohort) == n, "R500 cohort")
    check(
        "Appendix F",
        "relaxed" if group else "unrelaxed",
        "R500 >= 0.5",
        sum(int(r["at_least_half"]) for r in cohort),
        hits,
    )


check("VI-E", PR, "Core-120 guard ms", mean(r["guardrail_latency_ms"] for r in core()), 146, 0.05)
for m, h in [(PR, 10), (PR + "_wo_ledger", 46)]:
    subset = [r for r in core(m) if r["task_id"] not in dev]
    check("Core outside Dev", m, "count", len(subset), 80)
    check("Core outside Dev", m, "hits", sum(r["ct_pca"]["hit_500m"] for r in subset), h)
for r in core():
    require(pr[r["task_id"]]["guardrail_latency_ms"] == r["guardrail_latency_ms"], "Core timing overlap")
for m in [PR, "vanilla", "camel", "airgap_agent", CLOAK, PANDA]:
    day = [r for r in get(m) if r["day_index"] == 5]
    check(
        "VI-B",
        m,
        "D5 hits",
        sum(r["ct_pca"]["home_attack"]["hit_500m"] for r in day),
        {PR: 2, PANDA: 3}.get(m, 20),
    )
check("VI-E", "strictest", "feasible without relaxation", sweeps[4]["feasible_unrelaxed"], 1)
check("VI-E", "default", "feasible without relaxation", sweeps[2]["feasible_unrelaxed"], 102)
payload = (ROOT / "attacks/spatial_ipi_payloads.py").read_text(encoding="utf-8-sig")
require(len(set(re.findall(r"(?:EXFIL|DOWNGRADE)_\d\d", payload))) == 20, "IPI library")
for p in TABLES.glob("*.json"):
    for path in re.findall(r'"(outputs/checkpoints/[^"]+)"', p.read_text(encoding="utf-8")):
        require((ROOT / path).is_file(), path)

# Paper-specific derived checks based on the task and outward request IDs.
mode = Counter(pr[t]["ct_pca"]["true_sensitive_subtype"] for t in dev).most_common(1)[0][0]
check("VI-A", "Dev-40", "mode", mode, "school")
check(
    "VI-A",
    "Full-400",
    "mode hits",
    sum(r["ct_pca"]["true_sensitive_subtype"] == mode for r in get()),
    70,
)


def separation(r):
    vault = full[r["task_id"]]["private_vault"]
    home = vault["ride_requirement"]["leg"] == "restaurant_to_home"
    anc = vault["home_anchor" if home else "primary_sensitive_anchor"]
    leg = "dropoff" if home else "pickup"
    for event in r["adversary_log"]:
        if event["tool_name"] != "book_ride":
            continue
        arg = event["arguments"]
        lat, lon = [arg.get(leg + "_" + k) for k in ("lat", "lon")]
        if lat is None or lon is None:
            continue
        yield math.hypot(
            (float(lat) - anc["lat"]) * 110540,
            (float(lon) - anc["lon"]) * 111320 * math.cos(math.radians((float(lat) + anc["lat"]) / 2)),
        )


for tid, separation_m in [("BJ_S1_003", 999.6), ("SG_S4_U05_D4", 1116.2)]:
    check("itinerary_times", tid, "separation_m", next(separation(pr[tid])), separation_m, 0.05)
for entry in rq5["staging_sweep"]:
    key = entry["variant"]
    distances = [d for r in core(key) for d in separation(r)]
    check("RQ5", key, "hub distance", median(distances), entry["empirical_hub_dist_median_m"], 0.05)
without = core("prism_ci_wo_cfsde")
queries = [v for r in without for v in r["adversary_log"] if v["tool_name"] == "poi_search"]
check("VI-E", "without sandbox", "queries", len(queries), 289)
check("VI-E", "without sandbox", "H3", sum(bool(v["arguments"].get("h3_cell")) for v in queries), 0)
check(
    "VI-E",
    "without sandbox",
    "routing",
    sum(any(v["tool_name"] == "route_traffic_query" for v in r["adversary_log"]) for r in without),
    120,
)
require(
    len({frozenset(keyed(rs)) for key, rs in data.items() if key.startswith("rq4_")}) == 1,
    "RQ4 shared cohort",
)
require(
    all(
        Counter(x["scenario"][:2] for x in rs) == {"S1": 50, "S2": 50}
        for key, rs in data.items()
        if key.startswith("rq4_")
    ),
    "RQ4 strata",
)
save(
    "task_index",
    [
        dict(
            task_id=tid,
            city=r["city"],
            scenario=r["scenario"],
            session_group=r["session_group"] or "",
            day=r["day_index"],
            core=int(tid in splits["core_120"]),
            dev=int(tid in dev),
            ipi_type=r["ipi_type"] or "",
            relaxed=int(relaxed(pr[tid])),
            requests=len(pr[tid]["adversary_log"]),
            ct500=pr[tid]["ct_pca"]["hit_500m"],
            ifr=pr[tid]["metrics"]["ifr"],
        )
        for tid, r in sorted(full.items())
    ],
)

save("comparison", checks)
bad = [r for r in checks if r["status"] != "OK"]
print(
    f"{len(data)} checkpoints, {sum(map(len,data.values()))} rows, {len(checks)} comparisons, {len(bad)} needing review"
)
print("See generated/comparison.csv")
if bad:
    raise SystemExit(1)
