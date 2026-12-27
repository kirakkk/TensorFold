"""Check the 1M device test as data, without launching it."""
import json
import re

import verify_images as images


def verify():
    result = images.verify()
    path = images.HERE / "out/test_1m_gpu.exe"
    pe = path.read_bytes()
    module, _ = images.extract(pe[pe.index(images.MAGIC):])
    source = (images.HERE / "test_1m_gpu.hip").read_text(encoding="utf-8")
    calls = set(re.findall(r"^\s*RUN\((\w+),", source, re.M))
    images.require(calls == set(images.NAMES) and all(("hkv_" + name + "_kernel\0").encode() in module
                                              for name in calls), "incomplete 1M launch coverage")
    images.require(b"PASS test_1m_gpu" in pe, "wrong 1M executable")
    images.require(images.digest(images.code(module)) == result["identical_device_text_sha256"], "1M kernel code drift")
    result["artifacts"][str(path.relative_to(images.ROOT))] = dict(bytes=len(pe), sha256=images.digest(pe))
    result["long_device_executed"] = False
    return result


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
