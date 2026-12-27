"""Build and exercise the CPU bridge. This entry point never links or loads HIP."""

import os
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from hkv_policy import Qwen4Policy, as_float, bf16, pack_index, pack_kv, pool, scores, unpack_index

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
BRIDGE = OUT / "test_bridge.exe"
SEED = 8911


def build():
    OUT.mkdir(exist_ok=True)
    env = dict(os.environ, TMP=str(OUT), TEMP=str(OUT), TMPDIR=str(OUT))
    compiler = os.environ.get("CXX", "clang++")
    subprocess.run([compiler, "-std=c++17", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
                    "hkv_cpu.cpp", "hkv_store.cpp", "test_bridge.cpp", "-o", str(BRIDGE)],
                   cwd=ROOT, env=env, check=True)
    subprocess.run([str(BRIDGE)], cwd=ROOT, check=True)


def cases(rng):
    for iw in (132, 256):
        keys = bf16(rng.normal(size=(3200, 128)))
        for offset, size, mode, spec in [(0, 4, 0, 0), (2044, 4, 1, 0), (2046, 4, 0, 0),
                                         (2050, 4, 1, 1), (2060, 2, 1, 0), (12000, 64, 1, 0),
                                         (12000, 65, 1, 0), (2572, 65, 1, 1), (2030, 68, 1, 0),
                                         (1501, 1024, 1, 0),
                                         (2401, 4, 0, 0), (2401, 4, 1, 1), (2401, 4, 1, 0)]:
            iq = rng.normal(size=(size, 4, 128)).astype("f4")
            if offset == 2401:
                iq.fill(0)
            yield [size, offset, (offset+size)//4+2, iw, mode, 32, spec, size, 1], iq, keys
        for interval in (16, 32):
            for i in range(interval+2):
                yield [1, 2400+i, 620, iw, 1, interval, 0, 1, int(i==0)], rng.normal(size=(1, 4, 128)), keys
        # Warm, reuse, reject all, partially accept and refresh from the accepted prefix.
        for i, (offset, size, spec, accepted) in enumerate([(2481, 12, 0, 12), (2493, 1, 0, 1),
                                                            (2494, 4, 1, 0), (2494, 4, 1, 2), (2496, 1, 0, 1)]):
            yield [size, offset, 640, iw, 1, 32, spec, accepted, int(i==0)], rng.normal(size=(size, 4, 128)), keys


def cross_check():
    rng = np.random.default_rng(SEED)
    kv = bf16(rng.normal(size=(2, 2, 12, 256)))
    kv[0, 1, 0] = 0
    kv[1, 1, 0] = bf16(rng.normal(size=256) * 1.e-5)
    raw = bf16(rng.normal(size=(12, 128)))
    weights = rng.uniform(.7, 1.1, 128).astype("f4")
    fixtures = list(cases(rng))
    verified = score_count = 0
    max_diff = 0.
    with tempfile.TemporaryDirectory(dir=OUT) as temp:
        src, dst = Path(temp)/"in", Path(temp)/"out"
        with src.open("wb") as f:
            for a in (kv, raw, weights):
                a.tofile(f)
            for meta, iq, keys in fixtures:
                np.asarray(meta, dtype="<u4").tofile(f)
                iq.astype("<f4").tofile(f)
                keys[:meta[2]].tofile(f)
        subprocess.run([str(BRIDGE), "--fixtures", str(src), str(dst)], check=True)
        with dst.open("rb") as f:
            def compare(a):
                got = np.fromfile(f, dtype=a.dtype, count=a.size).reshape(a.shape)
                np.testing.assert_array_equal(got, a)
            compare(pack_kv(kv))
            pooled = pool(raw, weights, first=11)
            compare(pooled)
            compare(pack_index(pooled))
            for meta, iq, keys in fixtures:
                rows, offset, nb, iw, mode, interval, spec, accepted, reset = meta
                iq = iq.astype("f4")
                index = pack_index(keys[:nb]) if iw == 132 else keys[:nb]
                if reset:
                    ref = Qwen4Policy("hkv" if mode else "exact", interval)
                    compare(index)
                    if rows <= 4:
                        ref_sc = scores(iq, unpack_index(index), offset)
                        sc = np.fromfile(f, dtype="<f4", count=rows*nb).reshape(rows, nb)
                        np.testing.assert_array_equal(sc, ref_sc)
                        visible = np.isfinite(ref_sc)
                        max_diff = max(max_diff, float(np.max(np.abs(sc[visible]-ref_sc[visible]), initial=0)))
                        score_count += ref_sc.size
                pred = ref.select(iq, index, offset, bool(spec))
                ref.commit(accepted)
                compare(np.asarray(list(map(len, pred)), dtype="<i4"))
                ids = np.full((rows, 4132), -1, dtype="<i4")
                for r, positions in enumerate(pred):
                    assert (positions <= offset+r).all() and (np.diff(positions)>0).all()
                    ids[r, :len(positions)] = positions
                    verified += len(positions)
                compare(ids)
                st = ref.state
                compare(np.asarray([st.end, st.refresh, len(st.blocks), st.warm], dtype="<u4"))
                if offset == 12000 and rows == 64:
                    assert st.warm and len(st.blocks) == 1024
                if offset == 2400+interval and rows == 1:
                    assert st.refresh == offset+1
            assert not f.read(1)
    print(f"PASS NumPy seed={SEED} fixtures={len(fixtures)} IDs={verified} scores={score_count} max_abs={max_diff:g}")
    print("PASS KV bytes, raw mean/RMSNorm/RoPE, index bytes, masks, ties, cap=1024, refresh=16/32, commit")


def boundary():
    q = np.ones((4, 4, 128), dtype="f4")
    keys = np.ones((4, 128), dtype="f4")
    mask = np.isfinite(scores(q, keys, 2))
    np.testing.assert_array_equal(mask.sum(axis=1), [0, 1, 1, 1])
    # ReLU before the sum, and no BF16 rounding after FP32 dequantization.
    q[:, 1:] *= -1
    keys = pack_index(bf16(np.linspace(-.2, 1.1, 512).reshape(4, 128)))
    full = unpack_index(keys)
    assert np.any(full != as_float(bf16(full)))
    sc = scores(q, full, 15)
    assert (sc > 0).any() and np.any(sc != scores(q, as_float(bf16(full)), 15))
    rng = np.random.default_rng(417)
    iq = rng.normal(size=(12, 4, 128)).astype("f4")
    k = rng.normal(size=(712, 128)).astype("f4")
    policy = Qwen4Policy()
    original = policy.select(iq, k, 2800, True)
    exact = Qwen4Policy("exact").select(iq, k, 2800)
    for a, b in zip(original, exact):
        np.testing.assert_array_equal(a, b)
    k[701:] *= 2000
    iq[4:] *= -1
    changed = policy.select(iq, k, 2800, True)
    for a, b in zip(original[:4], changed[:4]):
        np.testing.assert_array_equal(a, b)
    print("PASS boundary pos=2/3/4/5 complete=0/1/1/1 FP32-dequant control and spec isolation")


if __name__ == "__main__":
    build()
    boundary()
    cross_check()
