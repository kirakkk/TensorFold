"""Read linked graph products as bytes, without loading HIP or launching a program."""
import json

import verify_images as images


def verify():
    result = images.verify()
    path = images.HERE / "out/test_graph_gpu.exe"
    exe = path.read_bytes()
    image, _ = images.extract(exe[exe.index(images.MAGIC):])
    images.require(images.digest(images.code(image)) == result["identical_device_text_sha256"],
               "graph test device code differs from native HKV")
    for name in images.NAMES:
        images.require(("hkv_" + name + "_kernel\0").encode() in image, "missing " + name)
    for label in (b"PASS dev_pos_nonrefresh_replay ", b"PASS test_graph_gpu"):
        images.require(label in exe, "missing graph result label")
    result["artifacts"][str(path.relative_to(images.ROOT))] = {
        "bytes": len(exe), "sha256": images.digest(exe),
    }
    result["graph_device_executed"] = False
    return result


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
