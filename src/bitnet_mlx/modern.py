# SPDX-License-Identifier: MIT
"""modern/1: outdated-module modernization, research suite aligned.

BitNet-mlx slot2 ternary compute, JuniorAGI_SDK slot16 composition
(+ AGI_SDK slot15 legacy), JuniorHome slot1 hub. Goldend slot28
protocol consumed, never forked; registry 28 slots / 22 pin:live.
One scanner + migration shape so a module audited in either repo
plans the same way in the other, against the live research suite:
edge210, desk207, globe213/214, desktop216 one tab, plane217,
align218, glass219, opt220, web3 glass221/opt222, mem224,
stack-now225, quant-ledger226.

Outdated = a surface the architecture already replaced: SVD logic
(JUNIOR_SVD=0, trit glass instead), 0.0.0.0 binds (loopback/stdio),
Docker default (stdlib native, operator separate), Apache/
noncommercial (MIT vendored, culled), borrowed persona names,
parquet storage (jsonl / trit pack), unprobed numpy/mlx/cuda
(probe, absent = skip_absent, parity before native), raw
socket/websocket (MCP stdio, packet_only pore), float on the hot
path (integer milli, magnitude outside), fetch/download in-module
(operator click only, fetch=false), long-chain/blockchain naming
(mem_ledger_array), list-recall memory (mem224 trit tiers).

Scan is pure text in, counts out; no I/O, never imports the module
under audit. Negation lines (JUNIOR_SVD=0, culled, refused, never,
false, skip_absent) are not findings: modern modules name what
they refuse. Hard findings hold the module; minor findings pass
with a plan; clean etches. Migration is proof-gated and
archive-never-delete: parity vs the Python oracle first, replace
second, cull only on an explicit release cut, one repo at a time.
Nothing here rewrites a live kernel for cleanliness.

Scorer 11*dot-9*ham gate-320, tie photon-held. Gaia I2_S internal
0x24, MS 0x49 export-only. Close-linked records, close256-v1:
sha256(prev_bytes + canonical json, ints only). Stdlib only, pure,
no socket/download/Docker default. Flags false sealed incl. train,
weights absent Track C, goldend bench not trained/future-proof.
Compliance not-responsible; descriptive/paper only.
"""
import hashlib
import json

SCHEMA = "modern/1"
DIM = 64
GATE = -320
HORIZON_MZ = 2000
RATE_MILLI = 50
PLANES = ("os", "vault", "notes", "media", "cad", "stock")
REPOS = {"juniorhome": 1, "bitnet_mlx": 2, "agi_sdk": 15,
         "junioragi_sdk": 16}
FLAGS = {"mint": False, "socket": False, "fetch": False,
         "model_pull": False, "ue5_launch": False, "ml_kem": False,
         "train": False, "advice": False, "executed": False,
         "actuate": False, "etch": False, "laser": False}
SUITE = ("edge210", "desk207", "globe214", "desktop216", "plane217",
         "align218", "glass219", "opt220", "web3_221_222", "mem224",
         "now225", "quant226")
NEG = ("junior_svd=0", "junior_svd = 0", "culled", "refused",
       "never", "false", "skip_absent", "not ", "no ", "absent",
       "forbidden", "archive-never-delete", "operator separate")
# id, needles, hard, penalty_milli, replacement, action
RULES = (
    ("svd", ("svd", "linalg", "eigh", "pinv"), True, 300,
     "glass219 trit folds", "archive_then_replace"),
    ("bind_all", ("0.0.0.0",), True, 300,
     "loopback/stdio edge210", "relabel_then_replace"),
    ("docker", ("dockerfile", "docker-compose", "docker.sock",
                "from docker", "import docker"), True, 200,
     "stdlib native, operator separate", "archive_then_replace"),
    ("apache", ("apache", "noncommercial", "cc by-nc"), True, 200,
     "MIT vendored", "cull_release_cut"),
    ("cuda", ("cuda", "tensorrt", "cudnn"), True, 200,
     "C11/NEON/Metal probe opt220", "probe_gate"),
    ("borrowed_name", ("fable", "astra"), False, 100,
     "canonical registry names", "relabel"),
    ("parquet", ("parquet",), False, 150,
     "jsonl / trit pack quant226", "archive_then_replace"),
    ("numpy", ("import numpy", "from numpy", "import np"), False, 100,
     "integer milli, probe skip_absent", "probe_gate"),
    ("mlx_raw", ("import mlx", "from mlx"), False, 100,
     "probe + parity now225", "probe_gate"),
    ("socket_raw", ("websocket", "socket.socket", "socketserver"),
     False, 150, "MCP stdio packet_only pore", "wire_pore"),
    ("float_hot", ("float(", "np.float", "float32", "float64"),
     False, 100, "milli outside, float_bytes=0", "relabel_then_replace"),
    ("fetch_raw", ("requests.get", "urlretrieve", "urllib.request",
                   "http.client"), False, 150,
     "operator click, fetch=false", "wire_pore"),
    ("chain_name", ("blockchain", "long_chain", "long-chain"),
     False, 100, "mem_ledger_array mem224", "relabel"),
    ("list_recall", ("[-n:]", "[-k:]", "last_n", "history[-"),
     False, 150, "mem224 trit tiers gate-320", "archive_then_replace"),
)
RULE_IDS = tuple(r[0] for r in RULES)


def _int(v, name):
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(name)
    return v


def _seal(prev_hex, body):
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"))
    h = hashlib.sha256(bytes.fromhex(prev_hex) + raw.encode()).hexdigest()
    return h[:16], h


def scan(text):
    """Pure text scan. Returns counts per rule id, hard/minor totals,
    modern_milli (1000 clean), class etched|passed|held. Lines that
    name a refusal (NEG markers) never count as findings."""
    if not isinstance(text, str):
        raise ValueError("text")
    counts = {rid: 0 for rid in RULE_IDS}
    for line in text.lower().splitlines():
        if any(n in line for n in NEG):
            continue
        for rid, needles, _hard, _pen, _rep, _act in RULES:
            if any(n in line for n in needles):
                counts[rid] += 1
    hard = sum(counts[r[0]] for r in RULES if r[2])
    minor = sum(counts[r[0]] for r in RULES if not r[2])
    penalty = sum(min(counts[r[0]], 4) * r[3] for r in RULES)
    modern = max(0, 1000 - penalty)
    cls = "held" if hard else "passed" if minor else "etched"
    return {"counts": counts, "hard": hard, "minor": minor,
            "findings": hard + minor, "modern_milli": modern,
            "class": cls, "rules": len(RULES)}


def plan(scan_result):
    """Ordered proof-gated migration steps for the findings present.
    Archive-never-delete; parity before replace; cull only on an
    explicit release cut; one repo at a time."""
    counts = scan_result["counts"]
    steps = []
    for rid, _n, hard, _pen, rep, act in RULES:
        if counts.get(rid):
            steps.append({"rule": rid, "count": counts[rid],
                          "hard": hard, "replacement": rep,
                          "action": act, "proof": "parity_then_replace",
                          "delete": False, "done": False})
    steps.sort(key=lambda s: (not s["hard"], s["rule"]))
    return {"steps": steps, "done": 0, "total": len(steps),
            "archive_never_delete": True, "one_repo_at_a_time": True,
            "cull": "explicit_release_cut_only"}


def score_masks(pa, na, pb, nb):
    """11*dot-9*ham over pos/neg masks, gate-320 tie photon-held."""
    agree = bin((pa & pb) | (na & nb)).count("1")
    oppose = bin((pa & nb) | (na & pb)).count("1")
    one_zero = bin((pa | na) ^ (pb | nb)).count("1")
    return 11 * agree - 29 * oppose - 9 * one_zero


def classify(score):
    _int(score, "score")
    if score > GATE:
        return "etched"
    if score == GATE:
        return "photon"
    return "passed"


def record(repo, module, text, prev_close_256):
    """One close-linked modernization record for a module's text."""
    if repo not in REPOS:
        raise ValueError("repo")
    if not isinstance(module, str) or not module:
        raise ValueError("module")
    if len(prev_close_256) != 64:
        raise ValueError("prev_close_256")
    int(prev_close_256, 16)
    s = scan(text)
    p = plan(s)
    body = {"schema": SCHEMA, "repo": repo, "slot": REPOS[repo],
            "module": module, "counts": s["counts"],
            "hard": s["hard"], "minor": s["minor"],
            "findings": s["findings"], "modern_milli": s["modern_milli"],
            "class": s["class"], "steps": p["total"], "done": 0,
            "suite": list(SUITE), "gate": GATE,
            "horizon_mz": HORIZON_MZ, "rate_milli": RATE_MILLI,
            "junior_svd": 0, "weights_absent": True,
            "close_formula_id": "close256-v1",
            "prev": prev_close_256, "flags": dict(FLAGS)}
    body["close"], body["close_256"] = _seal(
        prev_close_256,
        {k: v for k, v in body.items() if k != "flags"})
    return body


def verify(records):
    """Chain verify: prev links + close recompute, honest counts."""
    prev = None
    out = {"records": 0, "etched": 0, "passed": 0, "held": 0,
           "findings": 0}
    for r in records:
        if prev is not None and r["prev"] != prev:
            raise ValueError("prev link")
        body = {k: v for k, v in r.items()
                if k not in ("flags", "close", "close_256")}
        close, close_256 = _seal(r["prev"], body)
        if close != r["close"] or close_256 != r["close_256"]:
            raise ValueError("close recompute")
        if any(r["flags"].values()):
            raise ValueError("flags sealed")
        out["records"] += 1
        out[r["class"]] += 1
        out["findings"] += r["findings"]
        prev = r["close_256"]
    out["denominator"] = out["records"]
    return out


def align(records):
    """Cross-repo alignment: same schema/suite/gate/close formula;
    divergence named, never flipped."""
    if not records:
        raise ValueError("records")
    first = records[0]
    div = []
    for r in records[1:]:
        for k in ("schema", "suite", "gate", "close_formula_id",
                  "junior_svd"):
            if r[k] != first[k]:
                div.append(k)
    return {"aligned": not div, "divergence": sorted(set(div)),
            "repos": sorted({r["repo"] for r in records}),
            "modules": len(records)}


def telemetry(rec, active_pin):
    """Desktop216 one-tab row for a modernization record."""
    return {"tab": "telemetry", "repo": rec["repo"],
            "module": rec["module"], "class": rec["class"],
            "modern_milli": rec["modern_milli"],
            "hard": rec["hard"], "minor": rec["minor"],
            "steps": rec["steps"], "done": rec["done"],
            "active_pin": active_pin, "float_bytes": 0,
            "junior_svd": 0, "train": False,
            "close_formula_id": rec["close_formula_id"],
            "close": rec["close"], "weights_absent": True}


ROADMAP = (
    "svd_archive_replace", "bind_loopback", "docker_archive",
    "apache_cull_cut", "cuda_probe_gate", "borrowed_relabel",
    "parquet_archive", "numpy_mlx_probe", "socket_pore_wire",
    "float_milli", "fetch_operator", "chain_relabel",
    "list_recall_mem224", "parity_c11_rung", "release_cut",
)


def status(repo):
    if repo not in REPOS:
        raise ValueError("repo")
    return {"schema": SCHEMA, "repo": repo, "slot": REPOS[repo],
            "registry": "28/22", "suite": list(SUITE),
            "rules": len(RULES), "roadmap_done": 0,
            "roadmap_total": len(ROADMAP), "junior_svd": 0,
            "weights_absent": True, "flags": dict(FLAGS)}


_CLEAN = "import hashlib\n# JUNIOR_SVD=0, apache culled, never docker\n"
_DIRTY = ("import numpy as np\nx = np.linalg.svd(a)\n"
          "app.run(host='0.0.0.0')\nimport mlx.core as mx\n"
          "y = float(z)\n")


def bench(n=400):
    """Synthetic deterministic bench: alternating clean/dirty/minor
    module texts across both repos, close-linked. No accuracy claim."""
    _int(n, "n")
    prev = "00" * 32
    recs = []
    texts = (_CLEAN, _DIRTY, "import numpy as np\n",
             "name = 'blockchain_ledger'\n")
    repos = ("bitnet_mlx", "junioragi_sdk")
    for i in range(n):
        r = record(repos[i % 2], "mod%d" % i, texts[i % 4], prev)
        recs.append(r)
        prev = r["close_256"]
    v = verify(recs)
    body = {"schema": SCHEMA, "n": n, "etched": v["etched"],
            "passed": v["passed"], "held": v["held"],
            "findings": v["findings"], "denominator": v["denominator"],
            "aligned": align(recs)["aligned"]}
    body["close"], body["close_256"] = _seal(prev, body)
    return body


if __name__ == "__main__":
    print(json.dumps(bench(), sort_keys=True))
