"""Check embedded gfx1201 images without executing any device program."""
from hashlib import sha256
import json
from pathlib import Path
import re
import struct

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"
TARGET = b"hipv4-amdgcn-amd-amdhsa--gfx1201"
NAMES = (
    "stage_kv_idx pack_index pack_committed_blocks keep_tail unpack_int8_to_bf16 "
    "gather build_nonrefresh_ids mean_queries score_blocks top reserve_scores "
    "merge_groups expand_question question_union rerank_ids seed_warm"
).split()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def extract(bundle):
    require(bundle[:24] == MAGIC, "missing bundle header")
    n, = struct.unpack_from("<Q", bundle, 24)
    require(1 <= n <= 16, "unexpected target count")
    at = 32
    for _ in range(n):
        offset, size, length = struct.unpack_from("<QQQ", bundle, at)
        label = bundle[at + 24:at + 24 + length]
        at += 24 + length
        if label == TARGET:
            end = offset + size
            image = bundle[offset:end]
            require(len(image) == size and image[:6] == b"\x7fELF\x02\x01" and
                    struct.unpack_from("<H", image, 18)[0] == 224, "invalid AMDGPU ELF")
            return image, end
    raise ValueError("missing gfx1201 image")


def sections(image):
    shoff, = struct.unpack_from("<Q", image, 40)
    entsize, count, names = struct.unpack_from("<HHH", image, 58)
    require(entsize == 64 and names < count, "invalid section table")

    def section(i):
        header = shoff + entsize * i
        name, = struct.unpack_from("<I", image, header)
        start, length = struct.unpack_from("<QQ", image, header + 24)
        return name, image[start:start + length]

    strings = section(names)[1]
    result = {}
    for i in range(count):
        name, payload = section(i)
        key = strings[name:].split(b"\0", 1)[0]
        result[key] = payload
    return result


def code(image):
    text = sections(image).get(b".text")
    require(text, "missing device code")
    return text


def exported_symbols(parts):
    # hipcc generates a per-compilation symbol and can reorder dynamic symbols at link time.
    result = []
    for at, *entry in struct.iter_unpack("<IBBHQQ", parts[b".dynsym"]):
        name = parts[b".dynstr"][at:].split(b"\0", 1)[0]
        if re.fullmatch(b"__hip_cuid_[a-f0-9]{16}", name):
            name = b"__hip_cuid"
        result.append((name, entry))
    return sorted(result)


def compare_modules(native, installed):
    left, right = sections(native), sections(installed)
    for key in (b".text", b".rodata", b".note"):
        require(left[key] and left[key] == right[key], "device section differs: " + key.decode())
    require(exported_symbols(left) == exported_symbols(right), "device exports differ")


def verify():
    source = (HERE / "test_kernels_gpu.hip").read_text(encoding="utf-8")
    calls = set(re.findall(r"^\s*RUN\((\w+),", source, re.M))
    require(calls == set(NAMES), "standalone launch set differs: " + str(sorted(calls ^ set(NAMES))))
    native = ROOT / "zig-out/native-hip/bin/tensorfold-native.exe"
    module = ROOT / "zig-out/lib/hkv_gfx1201.hsaco"
    test = HERE / "out/test_kernels_gpu.exe"
    pe, bundle, exe = (f.read_bytes() for f in (native, module, test))
    matches = []
    found = []
    at = 0
    while (at := pe.find(MAGIC, at)) >= 0:
        image, size = extract(memoryview(pe)[at:])
        if b"hkv_stage_kv_idx_kernel\0" in bytes(image):
            matches.append(pe[at:at + size])
        found.append(digest(pe[at:at + size]))
        at += size
    require(len(found) == len(set(found)) == 34 and len(matches) == 1, "expected 33 groups and HKV")
    image, _ = extract(matches[0])
    compare_modules(image, extract(bundle)[0])
    standalone, _ = extract(exe[exe.index(MAGIC):])
    for name in NAMES:
        entry = ("hkv_" + name + "_kernel\0").encode()
        require(entry in image and entry in standalone, "missing " + name)
    require(code(image) == code(standalone), "device code differs")
    return {
        "artifacts": {str(f.relative_to(ROOT)): {"bytes": len(data), "sha256": digest(data)}
                      for f, data in zip((native, module, test), (pe, bundle, exe))},
        "native_hkv_bundle_sha256": digest(matches[0]),
        "base_modules": len(found) - 1,
        "kernel_entries": len(NAMES),
        "standalone_launch_sites": sorted(calls),
        "identical_device_text_sha256": digest(code(image)),
    }


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
