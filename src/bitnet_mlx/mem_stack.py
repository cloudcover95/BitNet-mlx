# SPDX-License-Identifier: MIT
"""memsys stack/1: BitNet-mlx x JuniorAGI_SDK full-stack memory.

JuniorCloud architecture: goldend slot28 protocol consumed, never
forked; registry 28 slots / 22 pin:live. BitNet-mlx slot2 is the
ternary compute surface (pure research, no UI bloat); AGI_SDK slot15
+ JuniorAGI_SDK slot16 are composition/router, not protocol.
JuniorAGI_SDK/memsys was a plain list store (short/long/episodic,
recall = last-N, no vector, plane, gate, or ledger). This module is
the aligned replacement contract, staged: tiers become trit dim64
records, recall becomes scorer-gated with abstention, consolidation
becomes etch-gated, every record close-linked.

Stdlib only, pure, no I/O, no socket, no download. Integer milli at
every boundary; float refused. JUNIOR_SVD=0. Flags false sealed.
Weights absent: Track C deterministic, BYOM proposes, engine
executes. Native MLX/C11/NEON only after bit-exact parity vs this
oracle + crash-safe probe; absent = skip_absent, never crash.
"""
import hashlib
import json

SCHEMA = "memsys-stack/1"
DIM = 64
GATE = -320
PLANES = ("os", "vault", "notes", "media", "cad", "stock")
TIERS = ("short", "long", "episodic")
SLOTS = {"bitnet_mlx": 2, "agi_sdk": 15, "junioragi_sdk": 16,
         "juniorhome": 1, "goldend": 28, "web3node": 13}
FLAGS = {"mint": False, "socket": False, "fetch": False,
         "model_pull": False, "ue5_launch": False, "ml_kem": False,
         "train": False, "advice": False, "executed": False,
         "actuate": False}
RATE_MILLI = 50  # goldend rate 0.05, sealed as milli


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


def score(a, b):
    """11*dot - 9*ham_L1, mask-native. Gate-320, tie photon-held."""
    pa, na = masks(a)
    pb, nb = masks(b)
    agree = (pa & pb) | (na & nb)
    oppose = (pa & nb) | (na & pb)
    one_zero = (pa | na) ^ (pb | nb)
    return 11 * agree.bit_count() - 29 * oppose.bit_count() \
        - 9 * one_zero.bit_count()


def classify(s):
    _int(s, "score")
    if s > GATE:
        return "etched"
    if s == GATE:
        return "photon"
    return "passed"


def pack_gaia(vec, ms=False):
    """Gaia I2_S internal 0->00 +1->01 -1->10 LSB-first ([0,1,-1,0]
    = 0x24); MS export-only -1->00 0->01 +1->10 (= 0x49), labelled."""
    code = {0: 0, 1: 1, -1: 2} if not ms else {-1: 0, 0: 1, 1: 2}
    out = bytearray()
    v = _vec(vec)
    for i in range(0, DIM, 4):
        byte = 0
        for k in range(4):
            byte |= code[v[i + k]] << (2 * k)
        out.append(byte)
    return bytes(out)


def unpack_gaia(data, ms=False):
    if len(data) != DIM // 4:
        raise ValueError("packed 16B")
    inv = {0: 0, 1: 1, 2: -1} if not ms else {0: -1, 1: 0, 2: 1}
    out = []
    for byte in data:
        for k in range(4):
            c = (byte >> (2 * k)) & 3
            if c == 3:
                raise ValueError("code 3 refused")
            out.append(inv[c])
    return tuple(out)


def quantize_milli(row_milli):
    """junior_absmean per-channel: gamma = Winsor-P95 capped mean
    |v|; strict deadband 2*|v|*n > sum(capped|v|) -> sign, tie 0.
    Magnitude milli stays outside the trit vec. Float refused."""
    row = [_int(v, "milli") for v in row_milli]
    if len(row) != DIM:
        raise ValueError("row dim64")
    mags = sorted(abs(v) for v in row)
    cap = mags[(95 * DIM) // 100 - 1] if mags[-1] else 0
    capped = [min(abs(v), cap) for v in row]
    total = sum(capped)
    if total == 0:
        return (0,) * DIM, 0
    vec = tuple((1 if v > 0 else -1) if 2 * abs(v) * DIM > total else 0
                for v in row)
    return vec, total // DIM


def _seal(body):
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"))
    h = hashlib.sha256(raw.encode()).hexdigest()
    return h[:16], h


class MemStack:
    """Tiers of trit records; recall gated, consolidation etched,
    ledger close-linked. Capacity overflow archives oldest short to
    long only through the gate; unetched overflow is held, counted,
    never silently dropped (archive-never-delete)."""

    def __init__(self, max_short=50, max_long=1000):
        self.max_short = _int(max_short, "max_short")
        self.max_long = _int(max_long, "max_long")
        self.tiers = {t: [] for t in TIERS}
        self.held = []
        self.prev_close = "0" * 16
        self.seq = 0

    def remember(self, vec, tier="short", plane="notes",
                 mag_milli=0, split_id="none"):
        if tier not in TIERS:
            raise ValueError("tier")
        if plane not in PLANES:
            raise ValueError("plane")
        _int(mag_milli, "mag_milli")
        if mag_milli < 0 or not isinstance(split_id, str) or not split_id:
            raise ValueError("mag/split")
        v = _vec(vec)
        pos, neg = masks(v)
        self.seq += 1
        body = {"schema": SCHEMA, "seq": self.seq, "tier": tier,
                "plane": plane, "pos": pos, "neg": neg,
                "mag_milli": mag_milli, "split_id": split_id,
                "gaia_hex": pack_gaia(v).hex(), "prev": self.prev_close,
                "flags": FLAGS, "junior_svd": 0, "train": False,
                "weights_present": False, "float_bytes": 0,
                "rate_milli": RATE_MILLI}
        body["close"], body["close_256"] = _seal(body)
        self.prev_close = body["close"]
        self.tiers[tier].append(body)
        if tier == "short" and len(self.tiers["short"]) > self.max_short:
            self._consolidate()
        if tier == "long" and len(self.tiers["long"]) > self.max_long:
            self.held.append(self.tiers["long"].pop(0))
        return body

    def _consolidate(self):
        oldest = self.tiers["short"].pop(0)
        if self.tiers["long"]:
            ref = self.tiers["long"][-1]
            s = score(unpack_gaia(bytes.fromhex(oldest["gaia_hex"])),
                      unpack_gaia(bytes.fromhex(ref["gaia_hex"])))
            if classify(s) != "etched":
                self.held.append(oldest)  # photon/passed: held, counted
                return
        self.tiers["long"].append(oldest)

    def recall(self, query_vec, tier="all", plane=None, topk=5):
        """Scorer-gated recall: etched only returned; photon/passed
        counted in denominator, abstention honest when none etch."""
        if tier != "all" and tier not in TIERS:
            raise ValueError("tier")
        if plane is not None and plane not in PLANES:
            raise ValueError("plane")
        _int(topk, "topk")
        q = _vec(query_vec)
        pool = [r for t in TIERS if tier in ("all", t)
                for r in self.tiers[t]
                if plane is None or r["plane"] == plane]
        scored = sorted(
            ((score(q, unpack_gaia(bytes.fromhex(r["gaia_hex"]))), r)
             for r in pool),
            key=lambda x: (-x[0], x[1]["seq"]))
        counts = {"etched": 0, "photon": 0, "passed": 0}
        hits = []
        for s, r in scored:
            c = classify(s)
            counts[c] += 1
            if c == "etched" and len(hits) < topk:
                hits.append({"seq": r["seq"], "tier": r["tier"],
                             "plane": r["plane"], "score": s,
                             "close": r["close"]})
        return {"hits": hits, "counts": counts, "scored": len(pool),
                "abstain": not hits, "gate": GATE,
                "weights_present": False, "train": False}

    def status(self):
        return {"schema": SCHEMA, "slots": SLOTS,
                "tiers": {t: len(self.tiers[t]) for t in TIERS},
                "held": len(self.held), "seq": self.seq,
                "tip": self.prev_close, "planes": list(PLANES),
                "flags": FLAGS, "junior_svd": 0, "train": False,
                "weights_present": False, "track": "C"}


def probe(native):
    """Crash-safe capability probe contract: caller supplies observed
    availability booleans; absent native = skip_absent labelled,
    Python oracle remains canonical. Never imports native here."""
    out = {}
    for name in ("mlx", "metal", "neon", "c11"):
        present = native.get(name, False)
        if not isinstance(present, bool):
            raise ValueError("probe bool")
        out[name] = "present_parity_gate" if present else "skip_absent"
    out["oracle"] = "python_stdlib"
    out["parity_required"] = "bit_exact_before_native"
    return out


def route(packet, votes):
    """AGI router: BYOM proposes, engine executes. Flagstaff 6-vote
    AND, deny = held. Packet carries plane + trit query only."""
    if packet.get("plane") not in PLANES:
        raise ValueError("plane")
    _vec(packet.get("vec", ()))
    keys = [f"v{i}_" for i in range(1, 7)]
    ok = all(any(k.startswith(p) and votes[k] is True for k in votes)
             for p in keys)
    return {"decision": "etched" if ok else "held",
            "packet_only": True, "executed": False,
            "weights_present": False, "train": False}


def bench(n=400):
    m = MemStack(max_short=64, max_long=10000)
    etched = photon = passed = abstain = 0
    for i in range(n):
        vec = tuple(1 if (i + j) % 3 == 0 else
                    (-1 if (i + j) % 3 == 1 else 0) for j in range(DIM))
        m.remember(vec, tier=TIERS[i % 3], plane=PLANES[i % 6],
                   mag_milli=100 + i % 50, split_id="bench224")
        r = m.recall(vec, topk=3)
        etched += r["counts"]["etched"]
        photon += r["counts"]["photon"]
        passed += r["counts"]["passed"]
        abstain += 1 if r["abstain"] else 0
    body = {"schema": SCHEMA, "n": n, "etched": etched,
            "photon": photon, "passed": passed, "abstain": abstain,
            "status": m.status(), "synthetic": True}
    body["close"], body["close_256"] = _seal(body)
    return body


if __name__ == "__main__":
    print(json.dumps(bench(), sort_keys=True))
