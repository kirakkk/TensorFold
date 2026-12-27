"""NumPy oracle for the single-stream Qwen4 indexer. Positions and offsets are zero-based."""

from dataclasses import dataclass
import numpy as np


def bf16(x):
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 32767 + ((u >> 16) & 1)) >> 16).astype("<u2")


def as_float(x):
    return (x.astype("<u4") << 16).view("<f4")


def quantize(x):
    scale = np.clip(np.abs(x).max(axis=-1) / np.float32(127), 2**-24, 65504).astype("<f2")
    q = np.rint(x / scale[..., None].astype("<f4")).clip(-127, 127).astype("i1")
    return q, scale


def pack_kv(x):
    # x [K/V, head, 4*blocks, 256] in BF16 bits.
    data = as_float(x.reshape(2, 2, -1, 4, 256).transpose(2, 0, 1, 3, 4))
    q, scale = quantize(data)
    return np.concatenate((q.reshape(-1, 4096).view("u1"), scale.reshape(-1, 16).view("u1")), axis=1)


def pack_index(x):
    q, scale = quantize(as_float(x))
    pad = np.zeros((len(q), 2), dtype="u1")
    return np.concatenate((q.view("u1"), scale[:, None].view("u1"), pad), axis=1)


def unpack_index(index):
    if index.dtype == np.uint16:
        return as_float(index)
    if index.dtype == np.uint8 and index.shape[1] == 132:
        return index[:, :128].view("i1").astype("f4") * index[:, 128:130].view("<f2").astype("f4")
    return np.asarray(index, dtype="f4")


def _reduce(x):
    while x.shape[-1] > 1:
        half = x.shape[-1] // 2
        x = x[..., :half] + x[..., half:]
    return x[..., 0]


def pool(raw, weight, first, theta=1.e7, eps=1.e-6):
    x = as_float(raw).reshape(-1, 4, 128).mean(axis=1, dtype="f4")
    x = as_float(bf16(x))
    sums = _reduce((x*x).reshape(-1, 4, 32))
    inv = 1 / np.sqrt(sums.sum(axis=1, dtype="f4") / 128 + eps)
    x = as_float(bf16(x * inv[:, None] * weight))
    freq = 1 / np.power(np.float32(theta), np.arange(32, dtype="f4") / 32)
    angle = (4 * (first + np.arange(len(x), dtype="f4")))[:, None] * freq
    c, s = np.cos(angle), np.sin(angle)
    lo, hi = x[:, :32], x[:, 32:64]
    return bf16(np.concatenate((lo*c - hi*s, lo*s + hi*c, x[:, 64:]), axis=1))


def score(q, k):
    # Mirror the 32-lane FP32 reduction, with a separate ReLU per head.
    dots = np.zeros((len(k), 4, 32), dtype="f4")
    for d in range(0, 128, 32):
        dots += k[:, None, d:d+32] * q[None, :, d:d+32]
    return np.maximum(0, _reduce(dots)).sum(axis=1, dtype="f4") / np.sqrt(np.float32(128))


def scores(q, keys, offset):
    out = np.full((len(q), len(keys)), -np.inf, dtype="f4")
    for r, row in enumerate(q):
        end = (offset + r + 1) // 4
        out[r, :end] = score(row, keys[:end])
    return out


def _top(q, k, ids, n=512):
    return ids[np.argsort(-score(q, k[ids]), kind="stable")[:n]]


def _tokens(blocks, tail, end):
    tok = (np.sort(blocks)[:, None]*4 + np.arange(4)).ravel()
    return np.concatenate((tok, np.arange(tail, end))).astype("i4")


@dataclass
class State:
    end: int
    refresh: int
    blocks: np.ndarray
    warm: bool = False


class Qwen4Policy:
    def __init__(self, mode="hkv", refresh_interval=32):
        if mode not in ("exact", "hkv") or refresh_interval not in (16, 32):
            raise ValueError("bad policy")
        self.mode, self.interval = mode, refresh_interval
        self.state = State(0, 0, np.empty(0, dtype="i4"))
        self.pending = None

    def select(self, q, block_k, offset, is_spec_verify=False):
        q = np.asarray(q, dtype="f4")
        s = len(q)
        end = offset + s
        nb = end//4
        k = unpack_index(block_k[:nb])
        if not s or offset < 0 or q.shape != (s, 4, 128) or k.shape != (nb, 128):
            raise ValueError("invalid shape or offset")
        self.pending = (offset, State(end, end, np.empty(0, dtype="i4")))
        if end <= 2048:
            return [np.arange(offset+i+1, dtype="i4") for i in range(s)]
        approx = self.mode == "hkv" and not is_spec_verify
        if approx and s == 1:
            prev = self.state
            if prev.end == offset and prev.blocks.size and end-prev.refresh <= self.interval-1+int(prev.warm):
                self.pending = (offset, State(end, prev.refresh, prev.blocks, prev.warm))
                return [_tokens(prev.blocks, prev.refresh//4*4, end)]
            blocks = np.sort(_top(q[0], k, np.arange(nb)))
            self.pending = (offset, State(end, end, blocks))
            return [_tokens(blocks, nb*4, end)]
        ids = np.arange(nb)
        if approx and s > 64:
            width = s//8
            groups = q[:width*8].reshape(8, width, 4, 128).mean(axis=1, dtype="f4")
            picks = [_top(g, k, ids, 256) for g in groups]
            ids = np.unique(np.concatenate([*picks, np.arange(max(0, offset//4-64), nb)]))
        chosen, result = [], []
        for i in range(s):
            e = offset+i+1
            visible = ids[ids < e//4]
            # An underfilled shortlist must score every complete causal block.
            if len(visible) < min(512, e//4):
                visible = np.arange(e//4)
            picked = _top(q[i], k, visible)
            chosen.append(picked)
            result.append(_tokens(picked, e//4*4, e))
        if approx and s <= 64:
            seeds = np.concatenate([a[:64] for a in chosen[-12:]])
            grown = np.unique((seeds[:, None]+[-1, 0, 1]).clip(0, nb-1))
            last = np.sort(chosen[-1])
            blocks = np.union1d(last, grown)
            if len(blocks) > 1024:
                blocks = np.union1d(last[:max(0, 1024-len(grown))], grown[:1024])
            result[-1] = _tokens(blocks, nb*4, end)
            self.pending = (offset, State(end, end, blocks, True))
        return result

    def commit(self, accepted):
        offset, next_state = self.pending
        if not 0 <= accepted <= next_state.end-offset:
            raise ValueError("invalid accepted prefix")
        if accepted:
            if offset+accepted == next_state.end:
                self.state = next_state
            else:
                self.state = State(offset+accepted, offset+accepted, np.empty(0, dtype="i4"))
        self.pending = None
