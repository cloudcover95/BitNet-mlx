# SPDX-License-Identifier: MIT
"""stack-now/1: BitNet-mlx + JuniorAGI_SDK at JuniorHome live stack.

Current-day alignment (2027-01-01): JuniorHome slot1 hub live with
edge210, globe213/214, desktop216 one-tab, plane217, align218,
glass219, opt220; web3node slot13 glass221/opt222; desk207 live in
JuniorAGI_SDK. Neither repo here carried plane identity, glass folds,
present_mask, gate-320, or telemetry rows. This module is the shared
contract both consume; goldend slot28 protocol consumed, never forked;
registry 28 slots / 22 pin:live.

BitNet-mlx slot2: ternary compute, pure research, no UI bloat.
JuniorAGI_SDK slot16 (+ AGI_SDK slot15 legacy): composition/router,
BYOM proposes, engine executes, packet_only. Neither is protocol.

Stdlib only, pure, no I/O, no socket, no download, no Docker default,
loopback/stdio only. Integer milli at boundaries; float refused.
JUNIOR_SVD=0. Flags false sealed incl. train. Weights absent, Track C
deterministic; goldend bench protocol, not trained, not future-proof.
Native MLX/Metal/NEON/C11 only after bit-exact parity vs this oracle
+ crash-safe probe; absent = skip_absent, never crash. Licence:
MIT vendored, Apache/noncommercial culled, GPL operator separate.
Legacy divergence (SVD reflection, Docker, 0.0.0.0 binds, borrowed
names) is culled by archive-never-delete slices, never silently
rewritten here. Compliance not-responsible; descriptive/paper only.
"""
import hashlib
import json

SCHEMA = "stack-now/1"
DIM = 64
GATE = -320
PLANES = ("os", "vault", "notes", "media", "cad", "stock")
SLOTS = {"juniorhome": 1, "bitnet_mlx": 2, "agi_sdk": 15,
         "junioragi_sdk": 16, "web3node": 13, "goldend": 28}
REPOS = {
    "bitnet_mlx": {"slot": 2, "role": "ternary_compute",
                   "ui": False, "native": ("mlx", "metal", "neon", "c11")},
    "junioragi_sdk": {"slot": 16, "role": "composition_router",
                      "ui": True, "native": ("c11",)},
}
# JuniorHome live surfaces both repos now speak. done = landed there;
# wiring inside each repo stays proof-gated below, never claimed.
LIVE = ("edge210", "globe213", "globe214", "desktop216", "plane217",
        "align218", "glass219", "opt220", "web3_glass221",
        "web3_opt222", "desk207", "mem224")
FLAGS = {"mint": False, "socket": False, "fetch": False,
         "model_pull": False, "ue5_launch": False, "ml_kem": False,
         "train": False, "advice": False, "executed": False,
         "actuate": False, "etch": False, "laser": False}
RATE_MILLI = 50
HORIZON_MZ = 2000


def _int(v, name):
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(name)
    return v


def _vec(vec):
    vec = tuple(vec)
    if len(vec) != DIM or any(isinstance(t, bool) or t not in (-1, 0, 1)
                              for t in vec):
        raise ValueError("vec dim64 trit")
    return vec


def masks(vec):
    pos = neg = 0
    for j, t in enumerate(_vec(vec)):
        if t == 1:
            pos |= 1 << j
        elif t == -1:
            neg |= 1 << j
    return pos, neg


def score_masks(pa, na, pb, nb):
    """11*dot - 9*ham_L1 mask-native (opt220 identity)."""
    agree = (pa & pb) | (na & nb)
    oppose = (pa & nb) | (na & pb)
    one_zero = (pa | na) ^ (pb | nb)
    return (11 * agree.bit_count() - 29 * oppose.bit_count()
            - 9 * one_zero.bit_count())


def classify(s):
    _int(s, "score")
    return "etched" if s > GATE else "photon" if s == GATE else "passed"


def pack_gaia(vec, ms=False):
    """Gaia I2_S internal 0->00 +1->01 -1->10 LSB-first
    ([0,1,-1,0]=0x24); MS export-only -1->00 0->01 +1->10 (=0x49)."""
    code = {0: 0, 1: 1, -1: 2} if not ms else {-1: 0, 0: 1, 1: 2}
    v, out = _vec(vec), bytearray()
    for i in range(0, DIM, 4):
        byte = 0
        for k in range(4):
            byte |= code[v[i + k]] << (2 * k)
        out.append(byte)
    return bytes(out)


def _seal(body):
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"))
    h = hashlib.sha256(raw.encode()).hexdigest()
    return h[:16], h


def plane_array(rows, split_id):
    """align218: 6 rows x dim64, canonical plane order, column j same
    slot every row. rows: {plane: (vec, mag_milli)}; absent plane =
    present_mask bit clear, never a measured zero row. Magnitude
    milli stays outside the trit vec. split_id hard, custody dial."""
    if not isinstance(split_id, str) or not split_id:
        raise ValueError("split_id")
    unknown = set(rows) - set(PLANES)
    if unknown:
        raise ValueError("unknown plane")
    out, present = [], 0
    for i, plane in enumerate(PLANES):
        if plane not in rows:
            out.append({"plane": plane, "present": False})
            continue
        vec, mag = rows[plane]
        _int(mag, "mag_milli")
        if mag < 0:
            raise ValueError("mag_milli")
        pos, neg = masks(vec)
        present |= 1 << i
        out.append({"plane": plane, "present": True,
                    "pos": pos, "neg": neg, "mag_milli": mag,
                    "gaia_hex": pack_gaia(vec).hex()})
    body = {"schema": SCHEMA, "split_id": split_id, "rows": out,
            "present_mask": present, "present": present.bit_count(),
            "denominator": 6, "float_bytes": 0, "flags": dict(FLAGS),
            "junior_svd": 0, "weights_absent": True}
    body["close"], body["close_256"] = _seal(
        {k: v for k, v in body.items() if k != "flags"})
    return body


# glass219 Descartes: dim64 = 4x4x4, j = x + 4y + 16z. Reflect folds
# are index-XOR block swaps on masks (opt220); no cell dicts.
def _reflect(mask, axis):
    if axis == "x":
        return _perm(mask, lambda j: j ^ 3)
    if axis == "y":
        return _perm(mask, lambda j: j ^ 12)
    if axis == "z":
        return _perm(mask, lambda j: j ^ 48)
    raise ValueError("axis")


def _perm(mask, f):
    out = 0
    m = mask
    while m:
        lsb = m & -m
        out |= 1 << f(lsb.bit_length() - 1)
        m ^= lsb
    return out


def glass_folds(array):
    """Fold diagnostics per present plane: reflect x/y/z + invert,
    scored vs own row, gate-320 tie photon-held. Denominator fixed
    27 (6 planes x 4 folds + 3 plane pairs); absent counted, never
    measured zero. Diagnostic only, pore candidate not wired."""
    rows = {r["plane"]: r for r in array["rows"] if r["present"]}
    counts = {"etched": 0, "photon": 0, "passed": 0, "absent": 0}
    for plane in PLANES:
        r = rows.get(plane)
        if r is None:
            counts["absent"] += 4
            continue
        for axis in ("x", "y", "z"):
            s = score_masks(r["pos"], r["neg"],
                            _reflect(r["pos"], axis),
                            _reflect(r["neg"], axis))
            counts[classify(s)] += 1
        counts[classify(score_masks(r["pos"], r["neg"],
                                    r["neg"], r["pos"]))] += 1
    for a, b in (("os", "stock"), ("vault", "cad"), ("notes", "media")):
        ra, rb = rows.get(a), rows.get(b)
        if ra is None or rb is None:
            counts["absent"] += 1
        else:
            counts[classify(score_masks(ra["pos"], ra["neg"],
                                        rb["pos"], rb["neg"]))] += 1
    counts["denominator"] = 27
    return counts


def telemetry(vec, mag_milli):
    """desktop216 one-tab row: dim64 trit counts, zero milli, packed
    bytes, float_bytes=0, weights_absent labelled, never stale-live."""
    pos, neg = masks(vec)
    _int(mag_milli, "mag_milli")
    zero = DIM - pos.bit_count() - neg.bit_count()
    return {"dim": DIM, "pos": pos.bit_count(), "neg": neg.bit_count(),
            "zero": zero, "zero_milli": zero * 1000 // DIM,
            "packed_bytes": DIM // 4, "float_bytes": 0,
            "mag_milli": mag_milli, "weights_absent": True,
            "track": "C", "train": False}


def probe(repo, native, present):
    """edge210 crash-safe probe: absent = skip_absent, never crash;
    present still needs bit-exact parity vs this oracle first."""
    if repo not in REPOS or native not in REPOS[repo]["native"]:
        raise ValueError("native")
    if not isinstance(present, bool):
        raise ValueError("present")
    return {"repo": repo, "native": native,
            "state": "parity_required" if present else "skip_absent",
            "wired": False}


def run_record(repo, plane, vec, mag_milli, split_id, prev_close):
    """juniorllm-inference-run/1 with plane217 loss fixed: plane,
    packed Gaia row, pos/neg masks, split_id all carried."""
    if repo not in REPOS or plane not in PLANES:
        raise ValueError("repo/plane")
    if not isinstance(split_id, str) or not split_id:
        raise ValueError("split_id")
    pos, neg = masks(vec)
    body = {"schema": "juniorllm-inference-run/1", "repo": repo,
            "slot": REPOS[repo]["slot"], "plane": plane,
            "gaia_hex": pack_gaia(vec).hex(), "pos": pos, "neg": neg,
            "mag_milli": _int(mag_milli, "mag_milli"),
            "split_id": split_id, "prev": prev_close,
            "gate": GATE, "horizon_mz": HORIZON_MZ,
            "rate_milli": RATE_MILLI, "flags": dict(FLAGS),
            "junior_svd": 0, "weights_absent": True, "train": False}
    body["close"], body["close_256"] = _seal(
        {k: v for k, v in body.items() if k != "flags"})
    return body


# Divergence cull: staged archive-never-delete slices, Cloud word per
# repo. Nothing here rewrites live kernels for cleanliness.
CULL = (
    ("svd_reflection", "junioragi_sdk", "archive, JUNIOR_SVD=0"),
    ("docker_default", "junioragi_sdk", "archive, stdlib/stdio"),
    ("bind_0000", "both", "loopback/stdio only"),
    ("borrowed_names", "junioragi_sdk", "archive, registry names"),
    ("apache_surface", "bitnet_mlx", "cull, MIT vendored only"),
    ("memsys_list_recall", "junioragi_sdk", "mem224 stack replaces"),
    ("ui_bloat", "bitnet_mlx", "pure research, no UI"),
)

ROADMAP = (
    ("mem224_land", "both", "stack module live, tests green"),
    ("now_land", "both", "this module live, tests green"),
    ("plane_wire", "both", "plane_array in recall/router path"),
    ("glass_wire", "both", "fold diagnostics in record"),
    ("telemetry_wire", "both", "desktop216 row emitted"),
    ("probe_parity", "bitnet_mlx", "mlx/metal/neon bit-exact"),
    ("c11_rung", "both", "scorer popcount parity + probe"),
    ("cull_slices", "both", "CULL archived, never deleted"),
    ("desk_parity", "junioragi_sdk", "desk207 == suite desk"),
    ("release_cut", "both", "clone/run/test offline one command"),
)


def status(repo):
    if repo not in REPOS:
        raise ValueError("repo")
    return {"schema": SCHEMA, "repo": repo, "slot": REPOS[repo]["slot"],
            "role": REPOS[repo]["role"], "live_surfaces": list(LIVE),
            "roadmap_done": 0, "roadmap_total": len(ROADMAP),
            "flags": dict(FLAGS), "junior_svd": 0,
            "weights_absent": True, "train": False,
            "goldend": "bench_protocol_not_trained_not_future_proof"}


def bench(n=400):
    """Synthetic deterministic; no accuracy claim. Rows = pattern
    vec + k flips per plane, some planes absent by construction."""
    _int(n, "n")
    etched = photon = passed = absent = present = 0
    for i in range(n):
        base = tuple(1 if (j * 7 + i) % 3 else -1 if (j + i) % 3
                     else 0 for j in range(DIM))
        rows = {}
        for p, plane in enumerate(PLANES):
            if (i + p) % 4 == 0:
                continue
            vec = list(base)
            for k in range((i + p) % 5):
                vec[(k * 13 + p) % DIM] = -vec[(k * 13 + p) % DIM] or 1
            rows[plane] = (tuple(vec), 100 + p)
        arr = plane_array(rows, "synthetic225")
        present += arr["present"]
        f = glass_folds(arr)
        etched += f["etched"]; photon += f["photon"]
        passed += f["passed"]; absent += f["absent"]
    body = {"schema": SCHEMA, "n": n, "present": present,
            "fold_etched": etched, "fold_photon": photon,
            "fold_passed": passed, "fold_absent": absent,
            "fold_denominator": 27 * n, "flags": dict(FLAGS),
            "junior_svd": 0, "weights_absent": True, "train": False}
    body["close"], body["close_256"] = _seal(
        {k: v for k, v in body.items() if k != "flags"})
    return body


if __name__ == "__main__":
    print(json.dumps(bench(), sort_keys=True))
