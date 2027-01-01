# SPDX-License-Identifier: MIT
"""mask232 - BitNet-mlx full stack, mask-native.

Bool is not optimal on Metal: a bool array is a byte
per element, unpacked, branchy; uint64 pos/neg masks
are one register, AND/OR/popcount do the whole dim64
vector. Same here: hot path ints only, booleans only
at the record boundary expanded from masks.

Full stack in one pure module, beside mem224 stack,
now225, quant226 ledger, modern227:
  quantize  integer milli -> junior_absmean Winsor-P95
            strict deadband, gamma milli outside,
            float/bool refused
  rows      6 planes os/vault/notes/media/cad/stock,
            present_mask, absent null never zero,
            hard split_id, layer tag
  infer     query trit dim64 x weight rows, scorer
            11*dot-9*ham gate-320 tie photon-held,
            vote_mask 6b pore == 63 deny=held
  glass     Descartes reflect x/y/z mask tables,
            fold diagnostics, denominator fixed
  fold      bit-sliced counters, no 64xplanes loop
  pack      nibble table Gaia I2_S 0x24 internal,
            MS 0x49 export-labelled, code 3 refused
  record    juniorllm-inference-run/1 plane/masks/
            packed/split/quant/telemetry, close seal
  box       cloneable blackbox, tuple state, shallow
            fork, zero deepcopy
  probe     mlx/metal/neon/c11 skip_absent, native
            only after bit-exact parity vs this oracle
  summary   prepare once, batch reuse, summary skips
            dicts/pack/seal close=None not a record

BitNet-mlx slot2 pure research, no UI. Goldend slot28
protocol consumed, never forked; registry 28/22;
JUNIOR_SVD=0; flags false sealed incl. train;
weights absent Track C; bench protocol not trained,
not future-proof; Apache culled. No accuracy claim;
custody overlap185/split198 unchanged. MIT, stdlib,
pure, no I/O, no import of sibling modules. Copy it
anywhere:  python3 mask.py
           python3 -m unittest test_mask
AS IS, not responsible.
"""
from __future__ import annotations
import hashlib, json
SCHEMA = "bitnet-mask/1"
DIM = 64; GATE = -320; FULL = (1 << DIM) - 1
PLANES = ("os", "vault", "notes", "media", "cad", "stock")
FLAG_NAMES = ("actuate", "advice", "etch", "executed",
 "fetch", "laser", "mint", "ml_kem", "model_pull",
 "parquet", "render", "socket", "spawn", "train",
 "ue5_launch")
FLAG_MASK = 0
VOTE_NAMES = ("present", "best_etched", "margin",
              "fold_etched", "sparsity", "gamma")
VOTE_ALL = (1 << len(VOTE_NAMES)) - 1
DECISIONS = ("passed", "photon", "etched", "held")
PROBES = ("mlx", "metal", "neon", "c11")
SEALED = {"gate": GATE, "dim": DIM, "train": 0,
          "model_pull": 0, "junior_svd": 0}
CANDIDATE = {"margin_thr": 40, "present_min": 3,
             "zero_max_milli": 500}

class MaskViolation(RuntimeError): pass

def _int(v, n, lo=None, hi=None):
    if isinstance(v, bool) or not isinstance(v, int):
        raise MaskViolation(n)
    if lo is not None and v < lo: raise MaskViolation(n)
    if hi is not None and v > hi: raise MaskViolation(n)
    return v

def _mask(v, n):
    return _int(v, n, 0, FULL)

def _split(s):
    if not isinstance(s, str) or not s:
        raise MaskViolation("split_id")
    return s

def seal(body):
    raw = json.dumps(body, sort_keys=True,
                     separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()

def resolve_vars(overrides=None):
    out = dict(CANDIDATE)
    for k, v in (overrides or {}).items():
        if k in SEALED or k not in CANDIDATE:
            raise MaskViolation(k)
        out[k] = _int(v, k, 0, 100000)
    return out

def masks(vec):
    if len(vec) != DIM: raise MaskViolation("dim")
    pos = neg = 0
    for j, t in enumerate(vec):
        _int(t, "trit", -1, 1)
        if t == 1: pos |= 1 << j
        elif t == -1: neg |= 1 << j
    return pos, neg

def vec_of(pos, neg):
    _mask(pos, "pos"); _mask(neg, "neg")
    if pos & neg: raise MaskViolation("overlap")
    return tuple(1 if pos >> j & 1 else
                 -1 if neg >> j & 1 else 0
                 for j in range(DIM))

def _pack_table(zero, pos_c, neg_c):
    tab = []
    for nib in range(256):
        b = 0
        for k in range(4):
            t = (nib >> (2 * k)) & 3
            if t == 3: b = -1; break
            b |= (pos_c if t == 1 else
                  neg_c if t == 2 else zero) << (2 * k)
        tab.append(b)
    return tuple(tab)

# internal trit code in nibble: 0 zero, 1 pos, 2 neg
_GAIA = _pack_table(0, 1, 2)   # 0->00 +1->01 -1->10
_MS = _pack_table(1, 2, 0)     # -1->00 0->01 +1->10

def pack_masks(pos, neg, mode="gaia"):
    _mask(pos, "pos"); _mask(neg, "neg")
    if pos & neg: raise MaskViolation("overlap")
    if mode not in ("gaia", "ms"):
        raise MaskViolation("mode")
    tab = _GAIA if mode == "gaia" else _MS
    out = bytearray()
    for j in range(0, DIM, 4):
        nib = 0
        for k in range(4):
            bit = 1 << (j + k)
            nib |= (1 if pos & bit else
                    2 if neg & bit else 0) << (2 * k)
        out.append(tab[nib])
    return bytes(out)

def unpack_masks(data, mode="gaia"):
    if len(data) != 16: raise MaskViolation("packed")
    if mode not in ("gaia", "ms"):
        raise MaskViolation("mode")
    pos = neg = 0
    for j, byte in enumerate(data):
        for k in range(4):
            c = (byte >> (2 * k)) & 3
            if c == 3: raise MaskViolation("code3")
            bit = 1 << (4 * j + k)
            if mode == "gaia":
                if c == 1: pos |= bit
                elif c == 2: neg |= bit
            else:
                if c == 2: pos |= bit
                elif c == 0: neg |= bit
    return pos, neg

def quantize_milli(values):
    """junior_absmean Winsor-P95, integer milli in.

    gamma = mean of capped |v|; trit nonzero iff
    2*|v|*n > sum(capped |v|), strict, tie -> 0.
    Returns (pos, neg, gamma_milli, zero_milli).
    """
    vals = [_int(v, "milli") for v in values]
    if len(vals) != DIM: raise MaskViolation("dim")
    ab = sorted(abs(v) for v in vals)
    cap = ab[min(DIM - 1, (95 * DIM) // 100)]
    total = sum(min(a, cap) for a in ab)
    pos = neg = 0
    for j, v in enumerate(vals):
        if 2 * abs(v) * DIM > total:
            if v > 0: pos |= 1 << j
            elif v < 0: neg |= 1 << j
    zero = DIM - (pos | neg).bit_count()
    return pos, neg, total // DIM, zero * 1000 // DIM

def score_masks(pa, na, pb, nb):
    agree = ((pa & pb) | (na & nb)).bit_count()
    oppose = ((pa & nb) | (na & pb)).bit_count()
    onezero = (((pa | na) ^ (pb | nb))).bit_count()
    dot = agree - oppose
    ham = onezero + 2 * oppose
    return 11 * dot - 9 * ham

def _class(s):
    return 2 if s > GATE else 1 if s == GATE else 0

def row(plane, vec, gamma_milli, split_id, layer=0):
    if plane not in PLANES: raise MaskViolation("plane")
    _int(gamma_milli, "gamma_milli", 0)
    _int(layer, "layer", 0, 100000)
    pos, neg = masks(vec)
    return (plane, pos, neg, gamma_milli,
            _split(split_id), layer)

def row_masks(plane, pos, neg, gamma_milli, split_id,
              layer=0):
    if plane not in PLANES: raise MaskViolation("plane")
    _mask(pos, "pos"); _mask(neg, "neg")
    if pos & neg: raise MaskViolation("overlap")
    _int(gamma_milli, "gamma_milli", 0)
    _int(layer, "layer", 0, 100000)
    return (plane, pos, neg, gamma_milli,
            _split(split_id), layer)

def prepare(rows, split_id):
    _split(split_id)
    seen = set(); entries = []
    for r in rows:
        plane, pos, neg, gamma, sid, layer = r
        if plane not in PLANES or plane in seen:
            raise MaskViolation("plane")
        if sid != split_id:
            raise MaskViolation("split_id")
        _mask(pos, "pos"); _mask(neg, "neg")
        if pos & neg: raise MaskViolation("overlap")
        seen.add(plane)
        entries.append((PLANES.index(plane), pos, neg,
                        gamma, layer))
    entries.sort()
    present = 0
    for e in entries: present |= 1 << e[0]
    return (split_id, present, tuple(entries))

def _add_bits(c, m):
    c0, c1, c2 = c
    carry = c0 & m; c0 ^= m
    carry2 = c1 & carry; c1 ^= carry
    c2 ^= carry2
    return (c0, c1, c2)

def _gt_bits(a, b):
    eq2 = ~(a[2] ^ b[2]) & FULL
    eq1 = ~(a[1] ^ b[1]) & FULL
    return ((a[2] & ~b[2]) |
            (eq2 & a[1] & ~b[1]) |
            (eq2 & eq1 & a[0] & ~b[0])) & FULL

def fold_masks(prepared):
    cp = cn = (0, 0, 0)
    for _, pos, neg, _, _ in prepared[2]:
        cp = _add_bits(cp, pos)
        cn = _add_bits(cn, neg)
    return _gt_bits(cp, cn), _gt_bits(cn, cp)

def _perm_tables(axis):
    perm = []
    for j in range(DIM):
        x, y, z = j % 4, (j // 4) % 4, j // 16
        if axis == 0: x = 3 - x
        elif axis == 1: y = 3 - y
        else: z = 3 - z
        perm.append(x + 4 * y + 16 * z)
    tabs = []
    for byte_i in range(8):
        tab = []
        for byte in range(256):
            out = 0
            for k in range(8):
                if byte >> k & 1:
                    out |= 1 << perm[8 * byte_i + k]
            tab.append(out)
        tabs.append(tuple(tab))
    return tuple(tabs)

_REFLECT = tuple(_perm_tables(a) for a in range(3))

def reflect(mask, axis):
    _mask(mask, "mask"); _int(axis, "axis", 0, 2)
    out = 0
    for i, tab in enumerate(_REFLECT[axis]):
        out |= tab[(mask >> (8 * i)) & 255]
    return out

def probe(name):
    if name not in PROBES: raise MaskViolation("probe")
    return {"probe": name, "state": "skip_absent",
            "parity_required": True,
            "native_wired": False,
            "watts_measured": False}

def telemetry(prepared):
    entries = prepared[2]
    trits = sum((p | n).bit_count()
                for _, p, n, _, _ in entries)
    denom = DIM * len(entries)
    return {"planes_present": len(entries),
            "present_mask": prepared[1],
            "trits": trits,
            "zero_milli": (1000 * (denom - trits) // denom
                           if denom else 1000),
            "packed_bytes": 16 * len(entries),
            "float_bytes": 0,
            "weights_absent": True,
            "embed_mode": "tied"}

def _core(qp, qn, prepared, dials):
    entries = prepared[2]
    scored = []
    for idx, pos, neg, gamma, layer in entries:
        scored.append((score_masks(qp, qn, pos, neg),
                       idx, pos, neg, gamma, layer))
    if not scored:
        return (0, -1, GATE - 1, 0, 0, 0, 0, 0)
    scored.sort(key=lambda t: (t[0], t[1]))
    best = scored[-1]
    second = scored[-2][0] if len(scored) > 1 else GATE - 1
    margin = best[0] - second
    fp, fn = fold_masks(prepared)
    fold_score = score_masks(qp, qn, fp, fn)
    zero_milli = telemetry(prepared)["zero_milli"]
    vote = 0
    if len(entries) >= dials["present_min"]: vote |= 1
    if best[0] > GATE: vote |= 2
    if margin >= dials["margin_thr"]: vote |= 4
    if fold_score > GATE: vote |= 8
    if zero_milli <= dials["zero_max_milli"]: vote |= 16
    if best[4] > 0: vote |= 32
    if vote == VOTE_ALL: decision = 2
    elif best[0] == GATE or margin == 0: decision = 1
    elif best[0] < GATE: decision = 0
    else: decision = 3
    return (decision, best[1], best[0], margin, vote,
            fold_score, best[2], best[3])

def summary_masks(qp, qn, prepared, overrides=None):
    _mask(qp, "pos"); _mask(qn, "neg")
    if qp & qn: raise MaskViolation("overlap")
    d = resolve_vars(overrides)
    dec, idx, best, margin, vote, fold, _, _ = \
        _core(qp, qn, prepared, d)
    return {"schema": SCHEMA, "summary_only": True,
            "close": None,
            "decision": DECISIONS[dec],
            "plane": PLANES[idx] if idx >= 0 else None,
            "score": best, "margin": margin,
            "vote_mask": vote, "fold_score": fold,
            "present_mask": prepared[1],
            "flag_mask": FLAG_MASK}

def infer_masks(qp, qn, prepared, overrides=None,
                prev_close=""):
    _mask(qp, "pos"); _mask(qn, "neg")
    if qp & qn: raise MaskViolation("overlap")
    if not isinstance(prev_close, str):
        raise MaskViolation("prev_close")
    d = resolve_vars(overrides)
    dec, idx, best, margin, vote, fold, bp, bn = \
        _core(qp, qn, prepared, d)
    entry = next((e for e in prepared[2] if e[0] == idx),
                 None)
    body = {
        "schema": "juniorllm-inference-run/1",
        "source": SCHEMA,
        "split_id": prepared[0],
        "plane": PLANES[idx] if idx >= 0 else None,
        "layer": entry[4] if entry else None,
        "decision": DECISIONS[dec],
        "score": best, "margin": margin,
        "gate": GATE, "fold_score": fold,
        "vote_mask": vote,
        "votes": {n: bool(vote >> i & 1)
                  for i, n in enumerate(VOTE_NAMES)},
        "present_mask": prepared[1],
        "pos_mask": bp, "neg_mask": bn,
        "packed_hex": (pack_masks(bp, bn).hex()
                       if entry else None),
        "packed_ms_hex": (pack_masks(bp, bn, "ms").hex()
                          if entry else None),
        "quant": {"gamma_milli": entry[3] if entry else 0,
                  "packed_bytes": 16 if entry else 0,
                  "float_bytes": 0,
                  "embed_mode": "tied",
                  "gamma_scope": "per_channel"},
        "telemetry": telemetry(prepared),
        "probe": [probe(p) for p in PROBES],
        "variables": d, "sealed": dict(SEALED),
        "flags": {n: bool(FLAG_MASK >> i & 1)
                  for i, n in enumerate(FLAG_NAMES)},
        "flag_mask": FLAG_MASK,
        "weights_absent": True,
        "prev_close": prev_close,
    }
    body["close_256"] = seal(body)
    body["close"] = body["close_256"][:16]
    return body

def infer(query, rows, split_id, overrides=None):
    qp, qn = masks(query)
    return infer_masks(qp, qn, prepare(rows, split_id),
                       overrides)

def infer_batch(items, prepared, overrides=None,
                summary=False):
    out = []
    for qp, qn in items:
        if summary:
            out.append(summary_masks(qp, qn, prepared,
                                     overrides))
        else:
            out.append(infer_masks(qp, qn, prepared,
                                   overrides))
    return out

def verify(rec):
    if not isinstance(rec, dict): return False
    body = {k: v for k, v in rec.items()
            if k not in ("close", "close_256")}
    if seal(body) != rec.get("close_256"): return False
    if rec.get("close") != rec["close_256"][:16]:
        return False
    if rec.get("packed_hex"):
        pos, neg = unpack_masks(
            bytes.fromhex(rec["packed_hex"]))
        if (pos, neg) != (rec["pos_mask"],
                          rec["neg_mask"]):
            return False
    return rec.get("flag_mask") == 0

class MaskBox:
    """Cloneable blackbox; tuple state, shallow fork."""
    def __init__(self, prepared, overrides=None,
                 state=(0, "", 0, 0)):
        self.prepared = prepared
        self.overrides = overrides
        self.state = state
    def clone(self):
        return MaskBox(self.prepared, self.overrides,
                       self.state)
    def __call__(self, qp, qn):
        step, prev, etched, held = self.state
        rec = infer_masks(qp, qn, self.prepared,
                          self.overrides, prev)
        dec = rec["decision"]
        self.state = (step + 1, rec["close"],
                      etched + (dec == "etched"),
                      held + (dec != "etched"))
        return {"schema": "bitnet-mask-box/1",
                "step": step, "record": rec,
                "state_mask": (1 if dec == "etched" else
                               2 if dec == "held" else
                               4 if dec == "photon" else 8),
                "flag_mask": FLAG_MASK}

def audit():
    return {"schema": SCHEMA,
            "stack": ["mem224", "now225", "quant226",
                      "modern227", "mask232"],
            "bool_hot_path": False,
            "junior_svd": 0, "train": False,
            "weights_absent": True,
            "roadmap_done": 0,
            "roadmap": ["mlx_parity", "metal_parity",
                        "neon_parity", "c11_parity",
                        "watts_m4", "ledger_wire",
                        "mem_wire", "cull_release"]}

def _gen(n, seed):
    x = seed
    def rnd():
        nonlocal x
        x = (1103515245 * x + 12345) & 0x7fffffff
        return x
    items = []
    for _ in range(n):
        q = [rnd() % 3 - 1 for _ in range(DIM)]
        rows = []
        for pi, plane in enumerate(PLANES):
            if pi % 3 == 2 and rnd() % 2: continue
            flips = rnd() % 9
            v = list(q)
            for _ in range(flips):
                v[rnd() % DIM] = rnd() % 3 - 1
            rows.append(row(plane, v, 100 + rnd() % 900,
                            "bench232", pi))
        items.append((q, rows))
    return items

def bench(n=400):
    counts = {d: 0 for d in DECISIONS}
    closes = []
    for q, rows in _gen(n, 232):
        rec = infer(q, rows, "bench232")
        counts[rec["decision"]] += 1
        closes.append(rec["close"])
    body = {"schema": SCHEMA, "n": n, "counts": counts,
            "denominator": n}
    body["close"] = seal({**body, "closes": closes})[:16]
    return body

if __name__ == "__main__":
    print(json.dumps(bench(), sort_keys=True))
