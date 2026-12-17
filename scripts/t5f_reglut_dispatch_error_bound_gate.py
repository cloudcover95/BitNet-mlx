#!/usr/bin/env python3
"""Error-bound gate for the d51c4ca t5f reglut / t5_i8 batch-dispatch kernels on REAL trained weights.

Lane: BitNet-mlx (Trit Pack & I2_S). Goal 2, "real pack checks".
Data rule (Nick, 2026-12-17): "real trained weights or dev data only, no synthetic."

What this file adds (additive; modifies no existing file):
  * Loads the unchanged scripts/t5f_reglut_i2s_batch_dispatch_bench.py (BitNet-mlx d51c4ca)
    from beside this file and runs BOTH of its kernel paths, "reglut" and "t5_i8", forced
    on the same T5FMatrix (one shared t5f buffer per layer) through Winsor's error bar.
  * Weights: REAL trained ternary weights, read-only, from a JuniorCloud R&D JEPA trit-pack
    artifact (JJP1 .jjp written by jtpc.core.save_pack, or the .npz written by jtp.model.save_pack).
    Default: /workspace/rd-sandbox/jepa_module/artifacts/jepa_code_ternary.jjp (ternary-QAT JEPA
    trained on real JuniorCloud repo code/text spans, R&D run_real.py 2026-12-17); override with
    --weights PATH. Every ternary layer in the pack (enc0-2, tgt0-2, pred0-2) is gated at its own
    trained shape. The t5 codes are d51c4ca t5f bytes (base-3, 5 trits/byte, LSB digit first,
    digit = trit + 1); gamma is the per-row absmean scale.
  * Activations: REAL dev data. Input rows are R&D's hashed byte 3/4-gram features (span 256,
    dim 1024, log1p counts, L2-normalised) of consecutive spans of the held-out dev corpus
    /workspace/rd-sandbox/gaia_module/train/corpus/heldout.bin (JuniorDrive, JuniorLLM,
    JuniorMemSys-Suite text; override with --corpus PATH). Hidden-layer inputs are the model's
    own forward pass on those features (tanh(Wx + b) in f64), and predictor inputs are
    [z | 1, pos/48] with pos the real span index inside the corpus, as in run_real.py.
    Batches are B = 1/4/8/16 consecutive real rows.
  * Error bar (Winsor's definition): max relative error = max|Y - R| / max|R| (max absolute
    error over all outputs divided by the largest absolute reference output; max absolute
    error if max|R| == 0). Pass: finite output and max relative error <= 1e-6. R is an f64
    reference from the same t5f codes, the same fp32 activations and the same fp32 gammas.
  * Dispatcher check: the path taken must be reglut at B=1 and t5_i8 at B>=4 (also B=2,3).
    Both paths must read the one t5f buffer of each layer.
  * Deliberate-breach cases that MUST trip the gate, on each real layer at B=16: a perturbed
    output (+1e-5 of max|R|), a wrong scale (gamma x1.01), and a tampered t5f code byte.
    These small injected perturbations are the only non-real modifications used.
  * Synthetic bench shapes are NOT used. Any breach of the bar, dispatcher mismatch, missing
    weights/corpus, or uncaught injected breach exits nonzero with a loud message.
  * --selftest runs WITHOUT the weights or corpus: it checks the metric, the stdlib .npy/.npz
    and JJP1 readers on tiny in-memory fixtures, the featurizer, and the dispatcher, and runs
    d51c4ca's own pure-Python JTR1 fixed vectors. It gates nothing on synthetic matrices.

Backends: with a C compiler on the box, d51c4ca's embedded C kernels are compiled exactly as
d51c4ca does (CBackend) and the f64 reference is d51c4ca's k_ref_t5_f64, cross-checked against
its pure-Python f64 reference (py_ref_f64). With no compiler, or --pure, d51c4ca's pure-Python
kernels and py_ref_f64 are used on the same real weights and activations.

Credits / provenance:
  * Winsor & Quant Error lane: JuniorQuant 740bf72 src/reglut_t5_error_bound_check.py. Its metric
    (max|Y-R| / max|R| vs an f64 reference from the same codes) and bar (<= 1e-6) are matched
    here; no code is copied.
  * BitNet-mlx d51c4ca scripts/t5f_reglut_i2s_batch_dispatch_bench.py (Trit Pack & I2_S): the
    kernels, T5FMatrix dispatcher, t5f helpers and references under test, loaded as-is.
  * JuniorCloud R&D: kernel-lab sandbox 2026-12-17 (RD-012 / RD-014; kernels.c,
    tests/test_kernels.py, RESULTS_2026-12-17.md; DESIGN_JEPA_TRITPACK_2026-12-17.md H2, H9),
    and the JEPA x trit-pack module (jepa_module, run_real.py / run_c.py) that trained the
    weights on real JuniorCloud dev data. Artifacts are read, never written.
  * RegLUT (arXiv 2612.08817, code MIT): idea only, no code copied.

Close rule: sha256(prev || pack || text)[:16]; pack = d51c4ca's SELFTEST_PACK. Rate 0.05 held.
Compatible engines: BitNet-mlx, JuniorLLM, web3node, stocksnode, JuniorQuant, JuniorStock.
Ports touched: Home, OSai, FieldCore, Flagstaff, JuniorLLM.
Bind 127.0.0.1 only (named, never opened: no sockets in this file).
mint/socket/layer_one/fetch/ue5_launch false. No model pull, no GGUF, no network, no Metal.

Usage:
  python3 scripts/t5f_reglut_dispatch_error_bound_gate.py --selftest
  python3 scripts/t5f_reglut_dispatch_error_bound_gate.py [--weights PATH] [--corpus PATH] [--pure]
Exit 0 = pass; nonzero = bound violated, dispatcher wrong, inputs missing, or breach missed.
"""
from __future__ import annotations

import ast
import ctypes
import hashlib
import importlib.util
import io
import json
import math
import os
import struct
import sys
import zipfile

RATE = 0.05
THRESHOLD = 1e-6          # Winsor bar (JuniorQuant 740bf72)
BATCHES = (1, 4, 8, 16)
BENCH_NAME = "t5f_reglut_i2s_batch_dispatch_bench.py"
PATHS = ("reglut", "t5_i8")
DEFAULT_WEIGHTS = "/workspace/rd-sandbox/jepa_module/artifacts/jepa_code_ternary.jjp"
DEFAULT_CORPUS = "/workspace/rd-sandbox/gaia_module/train/corpus/heldout.bin"
SPAN = 256
FEAT_DIM = 1024
MASK64 = (1 << 64) - 1


def load_bench():
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, BENCH_NAME)
    if not os.path.isfile(path):
        raise SystemExit("GATE ERROR: %s not found beside this file" % BENCH_NAME)
    spec = importlib.util.spec_from_file_location("t5f_d51c4ca", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, path


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


# ---- Winsor metric -------------------------------------------------------------
def measure(Y, R):
    """max abs err, max rel err = max|Y-R| / max|R| (Winsor 740bf72), finite flag."""
    errs = [abs(float(y) - float(r)) for y, r in zip(Y, R)]
    mx = max(errs) if errs else 0.0
    denom = max((abs(float(r)) for r in R), default=0.0)
    rel = mx / denom if denom > 0 else mx
    finite = all(math.isfinite(float(y)) for y in Y) and all(math.isfinite(float(r)) for r in R)
    return mx, rel, finite


def passes(rel, finite):
    return finite and rel <= THRESHOLD


# ---- stdlib readers for the real weight artifacts -------------------------------
def read_npy(b: bytes):
    """Minimal .npy v1/v2 reader: returns (descr, shape, flat list). Supports |u1 and <f4."""
    if b[:6] != b"\x93NUMPY":
        raise ValueError("not a .npy array")
    major = b[6]
    if major == 1:
        hl = struct.unpack("<H", b[8:10])[0]
        off = 10
    else:
        hl = struct.unpack("<I", b[8:12])[0]
        off = 12
    hdr = ast.literal_eval(b[off:off + hl].decode("latin1"))
    off += hl
    if hdr.get("fortran_order"):
        raise ValueError("fortran_order arrays not supported")
    descr = hdr["descr"]
    n = 1
    for s in hdr["shape"]:
        n *= s
    data = b[off:]
    if descr == "|u1":
        vals = list(data[:n])
    elif descr == "<f4":
        vals = list(struct.unpack("<%df" % n, data[:4 * n]))
    else:
        raise ValueError("unsupported dtype %s" % descr)
    return descr, tuple(hdr["shape"]), vals


def load_weights(path: str):
    """Return (manifest, {layer: {"M","K","t5": bytes, "gamma": [f32], "b": [f32]}}) from JJP1 or npz."""
    with open(path, "rb") as fh:
        raw = fh.read()
    layers = {}
    if raw[:4] == b"JJP1":
        hl = struct.unpack("<I", raw[4:8])[0]
        man = json.loads(raw[8:8 + hl].decode())
        if not man.get("ternary"):
            raise ValueError("pack is not ternary")
        off = 8 + hl
        for name in ("enc", "tgt", "pred"):
            for i, L in enumerate(man["layers"][name]):
                parts = []
                for s in L["sizes"]:
                    parts.append(raw[off:off + s])
                    off += s
                M, K = L["M"], L["K"]
                layers["%s%d" % (name, i)] = {
                    "M": M, "K": K, "t5": parts[0],
                    "gamma": list(struct.unpack("<%df" % M, parts[1])),
                    "b": list(struct.unpack("<%df" % M, parts[2]))}
        if off != len(raw):
            raise ValueError("JJP1 trailing bytes")
    elif raw[:2] == b"PK":
        z = zipfile.ZipFile(io.BytesIO(raw))
        man = json.loads(bytes(read_npy(z.read("manifest.npy"))[2]).decode())
        if not man.get("ternary"):
            raise ValueError("pack is not ternary")
        for name in ("enc", "tgt", "pred"):
            for i, (M, K) in enumerate(man["layers"][name]):
                key = "%s%d" % (name, i)
                _, shp, t5 = read_npy(z.read(key + "_t5.npy"))
                if tuple(shp) != (M, (K + 4) // 5):
                    raise ValueError("%s t5 shape %r" % (key, shp))
                layers[key] = {"M": M, "K": K, "t5": bytes(t5),
                               "gamma": read_npy(z.read(key + "_gamma.npy"))[2],
                               "b": read_npy(z.read(key + "_b.npy"))[2]}
    else:
        raise ValueError("unknown weight artifact (need JJP1 or npz)")
    return man, layers


# ---- real dev-data activations ---------------------------------------------------
def featurize_spans(buf: bytes, n_rows: int, span=SPAN, dim=FEAT_DIM):
    """R&D jtp.data_repo.featurize_spans, stdlib: L2-normalised log1p hashed 3/4-gram counts."""
    rows = []
    for s in range(n_rows):
        chunk = buf[s * span:(s + 1) * span]
        if len(chunk) < span:
            break
        X = [0.0] * dim
        b = chunk
        for p in range(len(b) - 3):
            h3 = (((b[p] * 1000003) ^ (b[p + 1] * 8191) ^ (b[p + 2] * 131)) * 2654435761) & MASK64
            h4 = ((h3 ^ (b[p + 3] * 40503)) * 2246822519) & MASK64
            X[(h3 >> 20) % dim] += 1.0
            X[(h4 >> 20) % dim] += 1.0
        X = [math.log1p(v) for v in X]
        nrm = math.sqrt(sum(v * v for v in X)) + 1e-9
        rows.append([f32(v / nrm) for v in X])
    return rows


# ---- report ----------------------------------------------------------------------
class Report:
    def __init__(self):
        self.rows = []
        self.fails = []

    def fail(self, msg):
        self.fails.append(msg)
        print("  !!! FAIL: %s" % msg)


def loud_exit(rep, what):
    if rep.fails:
        print("!" * 72)
        print("T5F REGLUT/I2_S ERROR-BOUND GATE FAILED (%d failures)" % len(rep.fails))
        for f in rep.fails:
            print("  - " + f)
        print("!" * 72)
        print("%s: FAIL" % what)
        return 1
    return 0


# ---- kernels -----------------------------------------------------------------------
class Runner:
    def __init__(self, D, pure):
        self.D = D
        self.be = None if pure else D.CBackend()
        self.c = self.be is not None and self.be.lib is not None

    @property
    def label(self):
        return "C" if self.c else "py"

    def matrix(self, lay):
        D = self.D
        m, k = lay["M"], lay["K"]
        rb = D.t5_row_bytes(k)
        if len(lay["t5"]) != m * rb:
            raise ValueError("t5 size mismatch")
        D.validate_t5_buffer(lay["t5"], m, k)
        if self.c:
            w = (ctypes.c_uint8 * (m * rb)).from_buffer_copy(lay["t5"])
            sc = (ctypes.c_float * m)(*lay["gamma"])
            return D.T5FMatrix(m, k, w, sc, self.be)
        frames = [D.encode_jtr1(D.unpack_t5(lay["t5"][r * rb:(r + 1) * rb], k), lay["gamma"][r])
                  for r in range(m)]
        return D.T5FMatrix.from_jtr1_rows(frames, None)

    def run(self, mat, X, b, path=None):
        """X: list of b rows (fp32 floats). Returns (flat Y list, path taken)."""
        if self.c:
            Xa = (ctypes.c_float * (b * mat.k))(*[v for r in X for v in r])
            Ya = (ctypes.c_float * (b * mat.m))()
            taken = mat.matmul_raw(Xa, Ya, b, 1, path)
            return list(Ya), taken
        y = mat.matmul(X, path)
        return [v for row in y for v in row], mat.last_path

    def ref(self, mat, X, b):
        if self.c:
            Xa = (ctypes.c_float * (b * mat.k))(*[v for r in X for v in r])
            R = (ctypes.c_double * (b * mat.m))()
            mat.be.lib.k_ref_t5_f64(mat.w, Xa, R, mat.scale, mat.m, mat.k, b)
            return list(R)
        ref = self.D.py_ref_f64(mat.w, X, [float(s) for s in mat.scale], mat.m, mat.k)
        return [v for row in ref for v in row]


def f64_forward_layer(D, lay, X):
    """f64 Wx (gamma * trit) + bias, used only to build the next layer's real activations."""
    m, k = lay["M"], lay["K"]
    rb = D.t5_row_bytes(k)
    trits = [D.unpack_t5(lay["t5"][r * rb:(r + 1) * rb], k) for r in range(m)]
    out = []
    for x in X:
        row = []
        for r in range(m):
            t = trits[r]
            row.append(float(lay["gamma"][r]) * math.fsum(t[j] * float(x[j]) for j in range(k))
                       + float(lay["b"][r]))
        out.append(row)
    return out


def build_inputs(D, layers, feats, a_dim):
    """Real activations per layer: encoder/target forward (tanh hidden), predictor [z|1,pos/48]."""
    n = len(feats)
    inputs = {}
    lat = {}
    for net in ("enc", "tgt"):
        h = feats
        for i in range(3):
            key = "%s%d" % (net, i)
            inputs[key] = h
            y = f64_forward_layer(D, layers[key], h)
            h = [[f32(math.tanh(v)) for v in row] for row in y] if i < 2 else y
        lat[net] = h
    z = lat["enc"]
    h = []
    for s in range(n):
        a = [1.0, (s % 48) / 48.0] if a_dim == 2 else [0.0] * a_dim
        h.append([f32(v) for v in z[s]] + [f32(v) for v in a])
    for i in range(3):
        key = "pred%d" % i
        inputs[key] = h
        y = f64_forward_layer(D, layers[key], h)
        h = [[f32(math.tanh(v)) for v in row] for row in y] if i < 2 else y
    return inputs


# ---- gate one real layer -------------------------------------------------------------
def gate_layer(rn, key, lay, rows_in, rep, verbose=True):
    mat = rn.matrix(lay)
    keep = []
    for b in BATCHES:
        X = rows_in[:b]
        if len(X) < b or len(X[0]) != lay["K"]:
            rep.fail("%s B=%d: activation shape mismatch (%d rows x %d)" % (key, b, len(X), len(X[0]) if X else 0))
            continue
        R = rn.ref(mat, X, b)
        outs = {}
        for p in PATHS:
            Y, _ = rn.run(mat, X, b, p)
            mx, rel, fin = measure(Y, R)
            ok = passes(rel, fin)
            outs[p] = Y
            rep.rows.append((rn.label, key, lay["M"], lay["K"], b, p, mx, rel, ok))
            if verbose:
                print("  %s %-5s M=%-4d K=%-5d B=%-3d %-7s max_abs=%.3e max_rel=%.3e bar=%.0e %s"
                      % (rn.label, key, lay["M"], lay["K"], b, p, mx, rel, THRESHOLD, "ok" if ok else "BREACH"))
            if not ok:
                rep.fail("%s %s %s B=%d max_rel=%.3e > %.0e or non-finite" % (rn.label, key, p, b, rel, THRESHOLD))
        want = "reglut" if b == 1 else "t5_i8"
        _, taken = rn.run(mat, X, b, None)
        okd = taken == want and mat.path_for(b) == want
        if verbose:
            print("  %s %-5s M=%-4d K=%-5d B=%-3d dispatch=%s (want %s) %s"
                  % (rn.label, key, lay["M"], lay["K"], b, taken, want, "ok" if okd else "WRONG"))
        if not okd:
            rep.fail("dispatcher %s %s B=%d took %s, want %s" % (rn.label, key, b, taken, want))
        keep.append((b, X, R, outs))
    for b in (2, 3):
        if mat.path_for(b) != "t5_i8":
            rep.fail("dispatcher %s %s B=%d -> %s, want t5_i8" % (rn.label, key, b, mat.path_for(b)))
    addr = mat.assert_single_resident()
    if verbose:
        print("  %s %-5s both paths read ONE t5f buffer @0x%x (%d bytes)" % (rn.label, key, addr, len(mat.w)))
    return mat, keep


def breach_cases(rn, key, mat, keep, rep, verbose=True):
    results = []
    for b, X, R, outs in keep:
        denom = max(abs(r) for r in R) or 1.0
        for p in PATHS:
            Y = list(outs[p])
            i = max(range(len(Y)), key=lambda j: abs(Y[j]))
            Y[i] = Y[i] + 1e-5 * denom * (1.0 if Y[i] >= 0 else -1.0)
            _, rel, fin = measure(Y, R)
            results.append(("perturbed output %s B=%d" % (p, b), rel, not passes(rel, fin)))
    b, X, R, outs = keep[-1]
    m = mat.m
    saved = list(mat.scale)
    try:
        for j in range(m):
            mat.scale[j] = f32(saved[j] * 1.01)
        for p in PATHS:
            Y, _ = rn.run(mat, X, b, p)
            _, rel, fin = measure(Y, R)
            results.append(("wrong scale x1.01 %s B=%d" % (p, b), rel, not passes(rel, fin)))
    finally:
        for j in range(m):
            mat.scale[j] = saved[j]
    idx = (m // 2) * mat.rb + mat.rb // 2
    orig = mat.w[idx]
    try:
        new = (orig + 1) % 243
        mat.w[idx] = new
        for p in PATHS:
            Y, _ = rn.run(mat, X, b, p)
            _, rel, fin = measure(Y, R)
            results.append(("tampered code byte %d->%d %s B=%d" % (orig, new, p, b), rel, not passes(rel, fin)))
    finally:
        mat.w[idx] = orig
    for p in PATHS:
        Y, _ = rn.run(mat, X, b, p)
        _, rel, fin = measure(Y, R)
        if not passes(rel, fin):
            rep.fail("%s %s restore after tamper: %s B=%d max_rel=%.3e" % (rn.label, key, p, b, rel))
    caught = 0
    for name, rel, tripped in results:
        caught += tripped
        if verbose and not tripped:
            print("  inject %s %-5s %-44s max_rel=%.3e -> MISSED" % (rn.label, key, name, rel))
        if not tripped:
            rep.fail("%s %s injected breach not caught: %s (max_rel=%.3e)" % (rn.label, key, name, rel))
    rels = [r[1] for r in results]
    print("  [%s] %s %-5s deliberate breaches tripped %d/%d (injected max_rel %.3e..%.3e)"
          % ("PASS" if caught == len(results) else "FAIL", rn.label, key, caught, len(results), min(rels), max(rels)))
    return caught, len(results)


# ---- checks ----------------------------------------------------------------------
def metric_checks(rep):
    ok = True
    mx, rel, fin = measure([1.0, 2.0 + 1e-7, -3.0], [1.0, 2.0, -3.0])
    ok &= abs(mx - 1e-7) < 1e-15 and abs(rel - 1e-7 / 3.0) < 1e-15 and fin
    _, rel2, _ = measure([0.001 + 1e-6, 5.0], [0.001, 5.0])
    ok &= abs(rel2 - 1e-6 / 5.0) < 1e-15
    _, rel3, _ = measure([0.0, 0.0], [0.0, 0.0])
    ok &= rel3 == 0.0
    _, _, fin4 = measure([float("nan")], [1.0])
    ok &= not fin4
    ok &= passes(1e-6, True) and not passes(1.0000001e-6, True) and not passes(0.0, False)
    print("  [%s] Winsor metric: max|Y-R| / max|R|, bar <= 1e-6 inclusive, non-finite fails"
          % ("PASS" if ok else "FAIL"))
    if not ok:
        rep.fail("metric definition self-check")


def bench_identity(D, path, rep):
    with open(path, "rb") as f:
        h = hashlib.sha256(f.read()).hexdigest()
    ps = hashlib.sha256(D.SELFTEST_PACK).hexdigest()[:16]
    ok = ps == D.SELFTEST_PACK_SHA16
    print("  [%s] loaded %s sha256 %s; SELFTEST_PACK sha16 %s" % ("PASS" if ok else "FAIL", BENCH_NAME, h[:16], ps))
    if not ok:
        rep.fail("d51c4ca SELFTEST_PACK pin mismatch")


def npy_bytes(descr, shape, payload):
    hdr = "{'descr': '%s', 'fortran_order': False, 'shape': %r, }" % (descr, tuple(shape))
    pad = (64 - (10 + len(hdr) + 1) % 64) % 64
    hdr = hdr + " " * pad + "\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hdr)) + hdr.encode("latin1") + payload


def reader_checks(D, rep):
    """Round-trip tiny in-memory fixtures through the stdlib npz and JJP1 readers."""
    M, K = 3, 7
    rb = D.t5_row_bytes(K)
    t5 = D.pack_t5([1, 0, -1, 1, 1, -1, 0]) + D.pack_t5([0, 0, 1, -1, 0, 1, 1]) + D.pack_t5([-1] * 7)
    g = [0.5, 0.25, 1.5]
    bb = [0.1, -0.2, 0.3]
    man = {"ternary": True, "layers": {"enc": [[M, K]], "tgt": [], "pred": []}}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("manifest.npy", npy_bytes("|u1", (len(json.dumps(man)),), json.dumps(man).encode()))
        z.writestr("enc0_t5.npy", npy_bytes("|u1", (M, rb), t5))
        z.writestr("enc0_gamma.npy", npy_bytes("<f4", (M,), struct.pack("<3f", *g)))
        z.writestr("enc0_b.npy", npy_bytes("<f4", (M,), struct.pack("<3f", *bb)))
    jman = {"magic": "JJP1", "ternary": True,
            "layers": {"enc": [{"M": M, "K": K, "sizes": [len(t5), 4 * M, 4 * M]}], "tgt": [], "pred": []}}
    h = json.dumps(jman).encode()
    jjp = b"JJP1" + struct.pack("<I", len(h)) + h + t5 + struct.pack("<3f", *g) + struct.pack("<3f", *bb)
    import tempfile
    res = []
    for tag, blob in (("npz", buf.getvalue()), ("JJP1", jjp)):
        fd, p = tempfile.mkstemp(prefix="t5f_gate_fixture_")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(blob)
            _, L = load_weights(p)
        finally:
            os.remove(p)
        e = L["enc0"]
        res.append(e["t5"] == t5 and e["M"] == M and e["K"] == K
                   and all(abs(a - c) < 1e-7 for a, c in zip(e["gamma"], g))
                   and all(abs(a - c) < 1e-7 for a, c in zip(e["b"], [f32(v) for v in bb])))
    ok = all(res)
    print("  [%s] stdlib readers: npz %s, JJP1 %s (in-memory format fixtures)"
          % ("PASS" if ok else "FAIL", "ok" if res[0] else "bad", "ok" if res[1] else "bad"))
    if not ok:
        rep.fail("weight reader self-check")


def featurizer_check(rep):
    rows = featurize_spans(bytes(range(256)) * 2, 2)
    ok = len(rows) == 2 and all(len(r) == FEAT_DIM for r in rows)
    ok &= all(abs(math.sqrt(sum(v * v for v in r)) - 1.0) < 1e-5 for r in rows)
    ok &= rows[0] == rows[1]
    print("  [%s] stdlib featurizer: 2 spans x %d, unit L2 norm" % ("PASS" if ok else "FAIL", FEAT_DIM))
    if not ok:
        rep.fail("featurizer self-check")


def dispatcher_check(D, rep):
    got = {}
    for b in (1, 2, 3, 4, 8, 16):
        m = D.T5FMatrix.__new__(D.T5FMatrix)
        got[b] = D.T5FMatrix.path_for(m, b)
    ok = got[1] == "reglut" and all(got[b] == "t5_i8" for b in (2, 3, 4, 8, 16))
    print("  [%s] dispatcher path_for: %s" % ("PASS" if ok else "FAIL", got))
    if not ok:
        rep.fail("dispatcher self-check")


def summary(rep, title):
    print(title)
    print("| backend | layer | M | K | B | path | max abs err | max rel err | vs 1e-6 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for bk, key, m, k, b, p, mx, rel, ok in rep.rows:
        print("| %s | %s | %d | %d | %d | %s | %.3e | %.3e | %s |" % (bk, key, m, k, b, p, mx, rel, "ok" if ok else "BREACH"))
    for p in PATHS:
        rs = [r[7] for r in rep.rows if r[5] == p]
        if rs:
            print("worst %s: max_rel=%.3e (bar 1e-6)" % (p, max(rs)))
    for key in sorted({r[1] for r in rep.rows}):
        rs = [r for r in rep.rows if r[1] == key]
        print("worst %-5s: reglut %.3e, t5_i8 %.3e" % (
            key, max(r[7] for r in rs if r[5] == "reglut"), max(r[7] for r in rs if r[5] == "t5_i8")))


def selftest(D, path):
    rep = Report()
    print("t5f reglut/I2_S dispatch error-bound gate selftest (no weights or corpus needed)")
    bench_identity(D, path, rep)
    metric_checks(rep)
    reader_checks(D, rep)
    featurizer_check(rep)
    dispatcher_check(D, rep)
    fv = D.check_fixed_vectors(D.pack_i2s, D.pack_t5)
    ok = fv == []
    print("  [%s] d51c4ca JTR1/t5f fixed vectors match pinned bytes %s" % ("PASS" if ok else "FAIL", fv))
    if not ok:
        rep.fail("d51c4ca fixed vectors")
    rc = loud_exit(rep, "selftest")
    print("selftest: %s (%d failures)" % ("PASS" if rc == 0 else "FAIL", len(rep.fails)))
    return rc


def _opt(argv, name, default):
    if name in argv:
        i = argv.index(name)
        if i + 1 >= len(argv):
            raise SystemExit("%s needs a value" % name)
        return argv[i + 1]
    return default


def full(D, path, argv):
    rep = Report()
    pure = "--pure" in argv
    wpath = _opt(argv, "--weights", DEFAULT_WEIGHTS)
    cpath = _opt(argv, "--corpus", DEFAULT_CORPUS)
    print("t5f reglut/I2_S dispatch error-bound gate on REAL trained weights | bar max_rel <= %.0e (Winsor 740bf72)"
          % THRESHOLD)
    bench_identity(D, path, rep)
    metric_checks(rep)
    for p, what in ((wpath, "weights"), (cpath, "corpus")):
        if not os.path.isfile(p):
            rep.fail("real %s not found: %s (no synthetic fallback)" % (what, p))
    if rep.fails:
        return loud_exit(rep, "gate")
    with open(wpath, "rb") as fh:
        wsha = hashlib.sha256(fh.read()).hexdigest()
    with open(cpath, "rb") as fh:
        corpus = fh.read()
    print("weights: %s sha256 %s" % (wpath, wsha))
    print("corpus : %s sha256 %s (%d bytes)" % (cpath, hashlib.sha256(corpus).hexdigest(), len(corpus)))
    man, layers = load_weights(wpath)
    a_dim = int(man["cfg"]["a_dim"])
    print("pack cfg: %s weights_root=%s ternary=%s" % (json.dumps(man["cfg"], sort_keys=True),
                                                     man.get("weights_root"), man.get("ternary")))
    n_rows = max(BATCHES)
    feats = featurize_spans(corpus, n_rows)
    if len(feats) < n_rows:
        rep.fail("corpus too short for %d spans" % n_rows)
        return loud_exit(rep, "gate")
    print("activations: %d real held-out dev-corpus spans (span %d, hashed 3/4-gram features, dim %d)"
          % (len(feats), SPAN, FEAT_DIM))
    inputs = build_inputs(D, layers, feats, a_dim)
    rn = Runner(D, pure)
    print("backend: %s" % (rn.be.info if rn.c else "pure-python (no compiler or --pure)"))
    order = ["enc0", "enc1", "enc2", "tgt0", "tgt1", "tgt2", "pred0", "pred1", "pred2"]
    for key in order:
        lay = layers[key]
        mat, keep = gate_layer(rn, key, lay, inputs[key], rep)
        breach_cases(rn, key, mat, keep, rep)
    # cross-check C reference against d51c4ca's pure-Python f64 reference on the real data
    if rn.c:
        worst = 0.0
        for key in order:
            lay = layers[key]
            mat = rn.matrix(lay)
            X = inputs[key][:16]
            Rc = rn.ref(mat, X, 16)
            Rp = [v for row in D.py_ref_f64(mat.w, X, [float(s) for s in mat.scale], mat.m, mat.k) for v in row]
            sc = max(abs(v) for v in Rp) or 1.0
            worst = max(worst, max(abs(a - c) for a, c in zip(Rc, Rp)) / sc)
        ok = worst <= 1e-12
        print("  [%s] C k_ref_t5_f64 == pure-Python py_ref_f64 on all real layers, worst rel diff %.2e"
              % ("PASS" if ok else "FAIL", worst))
        if not ok:
            rep.fail("C and Python f64 references disagree")
    summary(rep, "full gate table (real trained weights, real dev-data activations)")
    rc = loud_exit(rep, "gate")
    print("gate: %s (%d cases, %d failures)" % ("PASS" if rc == 0 else "FAIL", len(rep.rows), len(rep.fails)))
    return rc


def main(argv):
    D, path = load_bench()
    if "--selftest" in argv:
        return selftest(D, path)
    return full(D, path, argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
