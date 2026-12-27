"""Build synthetic Qwen4 retrieval requests offline. No tokenizer, model, client or server required."""
import argparse
import hashlib
import json
from pathlib import Path

# The case name gives the context tier for short tests and the input size for the two 1M tests.
LENGTH = {"32K": 3617, "128K": 32768, "256K": 65024, "400K": 119808, "512K": 524288, "960K": 960000}
FACTS = {"ORION": "713842", "LARK": "230519", "DUNE": "941705", "CEDAR": "160238",
         "FJORD": "825931", "IRIS": "574302", "PINE": "308746", "MESA": "692154"}
KEY_IDS = [[842, 1226], [43, 8821], [35, 47728], [59964, 905], [37, 41, 4136], [2712, 1580], [47, 3848], [44, 62371]]
START = [248045, 846, 198, 4274, 411, 1433, 321, 5909, 1754, 23185, 3150, 6681, 13, 198]
LABEL = [198, 52726, 3150, 25, 220]  # newline and "Verified record: "
# Ask for exact KEY=VALUE lines in order, then a Python parser with tests. Thinking is off.
FOUR = [198, 3601, 314, 1433, 13, 14122, 279, 2943, 23185, 7189, 303, 1906, 25, 2639, 1226, 11, 436, 8821, 11,
         414, 47728, 11, 225505, 905, 13, 4980, 440, 279, 2943, 4965, 11671, 28, 23087, 11, 799, 791, 1500,
         11, 874, 12258, 11, 874, 31969, 13, 4844, 3165, 264, 4434, 12654, 709, 4563, 30252, 32052, 8, 310,
         9307, 1754, 4590, 46730, 869, 11, 7602, 9496, 6679, 321, 21814, 7189, 11, 321, 460, 449, 11128,
         10675, 13, 28763, 913, 29642, 11, 89274, 5853, 11, 321, 4590, 11346, 4821, 6813, 13, 248046, 198,
         248045, 74455, 198, 248068, 248069]
EIGHT = [198, 3601, 314, 1433, 13, 3301, 660, 7810, 23185, 7189, 303, 411, 1906, 25, 2639, 1226, 11, 436,
         8821, 11, 414, 47728, 11, 225505, 905, 11, 426, 41, 4136, 11, 15769, 1580, 11, 387, 3848, 11, 380,
         62371, 13, 4980, 6849, 440, 6681, 7810, 4965, 11671, 28, 23087, 11, 799, 791, 1500, 11, 4590, 17955,
         11, 874, 12258, 11, 874, 31969, 13, 4844, 3165, 264, 4434, 12654, 709, 310, 4563, 321, 1716, 660,
         7810, 7189, 13, 28763, 11346, 5853, 321, 4821, 6813, 13, 248046, 198, 248045, 74455, 198, 248068,
         248069]
EXPECTED = {
    "32K": "4e68a783d2d24756a974b687e0aa3307fde7454dffc1c4bf2a2b15c3fc65e6b3",
    "128K": "21506da0e2fb88ba803751da7007b59216a336279b7f13c3acdce2fdc5bee8bf",
    "256K": "67b1c8fc7e536e858dff38388d915cba8b55121661a83580eb900c778aeecfd0",
    "400K": "736eca1900d0db87ddbb151853b162ed18fce7b9c677034e5af7fb39fb099816",
    "512K": "91ad9b4cf336454b66c011e7a6c8d7ed5997088528e9f11b67f32f0fd769ff37",
    "960K": "3e17fa2a1f897dab947b89b1c942846d241e72dfa2fc8a45a1520ce9e7f3c449",
}

# Single space-prefixed words from the pinned vocabulary. No filler token is a digit or '='.
ROLE = (
    2015, 13234, 1809, 5395, 11525, 9173, 7374, 5404, 22839, 6436, 10756, 23167, 9752, 8214, 5286, 6171,
    2902, 19568, 4314, 7410, 2693, 6700, 7300, 10352, 27187, 30067, 35197, 14967, 14268, 17181, 6238, 5497,
    43241, 26578, 42672, 8057, 23011, 7020, 48038, 29659, 27825, 11141, 13819, 17313, 18387, 42787, 20551, 4614,
    9875, 11315, 3049, 4155, 36084, 16359, 25276, 6009, 17697, 37462, 22425, 5813, 6396, 8005, 9086, 51715,
)
ACT = (
    9770, 11653, 21250, 1669, 14936, 13293, 59700, 8379, 5642, 26824, 8097, 23098, 54314, 5312, 7246, 18884,
    3955, 14135, 10321, 1429, 12784, 16384, 26164, 25654, 23354, 9469, 2047, 23928, 12152, 13675, 5617, 7888,
    8660, 23235, 33872, 5324, 10503, 12495, 25530, 9734, 12076, 46396, 12539, 5995, 49992, 6725, 4800, 7172,
    16155, 26899, 23191, 2530, 38791, 26137, 17852, 45867, 7463, 10779, 16676, 10782, 6568, 8704, 7021, 13332,
)
ADJ = (
    2438, 6105, 5983, 4022, 3565, 18016, 13358, 13477, 14527, 6414, 17024, 17676, 24142, 38486, 6121, 3000,
    2526, 15740, 3349, 2235, 491, 6278, 11012, 12655, 1822, 569, 843, 8358, 1496, 3238, 8156, 4570,
    13643, 27786, 15484, 8906, 22426, 17942, 33101, 17631, 17531, 14590, 1724, 5902, 4101, 4147, 2400, 8545,
    4625, 9057, 9766, 2708, 9613, 20413, 18508, 15203, 8434, 3889, 17496, 7920, 12955, 2136, 3929, 1142,
)
AREA = (
    9897, 9514, 10663, 9422, 9506, 9229, 21664, 9041, 3177, 6092, 8520, 15822, 13245, 14367, 21128, 2981,
    2812, 3302, 2002, 3809, 5926, 3603, 2919, 3807, 6925, 2393, 8329, 4998, 6522, 4477, 4706, 7094,
    12050, 10151, 6355, 1880, 5640, 9163, 569, 2730, 7785, 2279, 13159, 7524, 4797, 7318, 2478, 13176,
    2790, 12552, 5459, 3594, 13721, 9541, 4128, 7803, 9220, 16242, 13469, 2902, 6135, 32469, 4649, 2046,
)
SITE = (
    5459, 13759, 17587, 20618, 7803, 5926, 4599, 2812, 6522, 4998, 3436, 9220, 3626, 7808, 13159, 13592,
    2660, 23223, 3990, 5300, 5883, 8512, 2956, 1777, 5759, 18694, 2424, 8858, 19204, 6150, 4821, 1752,
    8582, 24813, 8369, 3013, 2981, 3602, 2842, 5817, 2255, 6220, 9057, 8551, 6784, 2418, 2982, 1675,
    12124, 4751, 3008, 5171, 18921, 17471, 3433, 6236, 10413, 9488, 8329, 29128, 1500, 12999, 7087, 21117,
)
TIME = (
    6353, 3988, 11129, 12967, 7071, 1248, 2716, 1118, 1483, 16556, 7094, 12050, 10151, 2136, 1534, 3200,
    14647, 5611, 9483, 8729, 3175, 3603, 2812, 4706, 3302, 1809, 569, 2018, 4688, 3813, 3809, 2902,
)
EVENT = (
    1484, 6206, 6236, 6990, 15322, 3814, 13071, 1746, 523, 10849, 4706, 18213, 1420, 944, 1387, 8151,
    3098, 1834, 3669, 6380, 12872, 1228, 24279, 9524, 1830, 20196, 3286, 6741, 2353, 4625, 2393, 2313,
)


def positions(case):
    if case == "32K":
        return [200, 900, 1600, 2300]
    if case == "512K":
        return [8000 + 71000 * i for i in range(8)]
    if case == "960K":
        return [8000, 140000, 280000, 420000, 560000, 700000, 830000, 945000]
    last = {"128K": 30720, "256K": 63488, "400K": 117760}[case]
    return [2048 + (last - 2048) * i // 7 for i in range(8)]


def digits(value):
    return [15 + int(d) for d in str(value)]


def log_lines():
    ids = []
    for i in range(100):
        ids += [2132, 220, *digits(i), 25, 561, 6353, 13234, 9770, 279, 13759, 321, 5743, 279, 7141, 310,
                26748, 220, *digits(i % 17), 13, 561, 11129, 13234, 21250, 279, 1433, 13, 198]
    return ids


def paragraphs(case):
    ids = START + [198, 198]
    # Odd multiplication permutes the 32-bit paragraph IDs. No per-token encoding or nested history copies.
    seed = 0 if case == "512K" else 1 << 20
    for i in range(seed, seed + LENGTH[case] // 16 + 1):
        x = ((i + 1) * 0x9E3779B1) & 0xffffffff
        y = ((x ^ (x >> 16)) * 0x85EBCA6B) & 0xffffffff
        # The local engineer inspected the old river bridge near central north station before morning training.
        ids.extend((760, ADJ[x & 63], ROLE[x >> 6 & 63], ACT[x >> 12 & 63],
                    279, ADJ[y & 63], AREA[y >> 6 & 63], SITE[y >> 12 & 63],
                    (3043, 28428, 4661, 4732)[x >> 18 & 3], ADJ[x >> 20 & 63], AREA[x >> 26], SITE[y >> 18 & 63],
                    (1238, 1518, 2261, 2094)[y >> 24 & 3], TIME[y >> 26 & 31], EVENT[x >> 15 & 31], 13))
    return ids


def make_request(case, draft):
    size = LENGTH[case]
    long_input = case in ("512K", "960K")
    end = FOUR if case == "32K" else EIGHT
    ids = paragraphs(case)[:size - len(end)] if long_input else START.copy()
    filler = log_lines()

    def fill(stop):
        n = stop - len(ids)
        if n < 0:
            raise ValueError("overlapping records")
        ids.extend((filler * (1 + n // len(filler)))[:n])

    for pos, key, value in zip(positions(case), KEY_IDS, FACTS.values()):
        record = [*LABEL, *key, 28, *digits(value), 198]
        at = pos - len(LABEL)
        if not long_input:
            fill(at)
        ids[at:at + len(record)] = record
    fill(size - len(end))
    ids.extend(end)
    digest = hashlib.sha256(",".join(map(str, ids)).encode("ascii")).hexdigest()
    if len(ids) != size or digest != EXPECTED[case]:
        raise ValueError("prompt identity mismatch")
    return dict(model="qwen4-35b-a3b", prompt=ids, temperature=0, seed=1234, max_tokens=256 if long_input else 512,
                draft=draft, return_token_ids=True, stream=True, ignore_eos=True,
                stream_options=dict(include_usage=True, tensorfold_token_stream_version=1))


def score(case, text):
    keys = list(FACTS)[:len(positions(case))]
    expected = [key + "=" + FACTS[key] for key in keys]
    lines = text.splitlines()
    first = lines[:len(keys)]
    hits = sum([s for s in first if s.startswith(k + "=")] == [v] for k, v in zip(keys, expected))
    return dict(first_lines=hits, ordered=first == expected, anywhere=sum(v in lines for v in expected), total=len(keys))


def score_stream(case, path):
    """Read the server's single-choice completion SSE and verify the raw token stream before scoring."""
    ids, pieces = [], []
    done = False
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if done:
            raise ValueError("data after stream end")
        if data == "[DONE]":
            done = True
            continue
        event = json.loads(data)
        if "error" in event:
            raise ValueError(event["error"])
        if event.get("object") == "tensorfold.token.chunk":
            if event.get("version") != 1 or event.get("offset") != len(ids):
                raise ValueError("noncontiguous token chunk")
            ids.extend(event["token_ids"])
        for choice in event.get("choices", []):
            if choice.get("index", 0) != 0:
                raise ValueError("expected one completion")
            pieces.append(choice.get("text", ""))
    expected = 256 if case in ("512K", "960K") else 512
    if not done or len(ids) != expected or not any(pieces):
        raise ValueError("incomplete completion or wrong token count")
    digest = hashlib.sha256(",".join(map(str, ids)).encode("ascii")).hexdigest()
    return dict(score(case, "".join(pieces)), tokens=len(ids), token_sha256=digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=LENGTH)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path, help="create a new /v1/completions request JSON file")
    group.add_argument("--stream", type=Path, help="score a saved completion SSE response and hash the raw token IDs")
    group.add_argument("--score", type=Path, help="score a UTF-8 file containing just the generated text")
    parser.add_argument("--plain", action="store_true", help="disable drafts for the comparison request")
    args = parser.parse_args()
    if args.stream:
        print(json.dumps(score_stream(args.case, args.stream)))
        return
    if args.score:
        print(json.dumps(score(args.case, args.score.read_text(encoding="utf-8"))))
        return
    request = make_request(args.case, not args.plain and args.case in ("32K", "128K", "256K"))
    with args.output.open("xb") as out:
        out.write(json.dumps(request, separators=(",", ":")).encode("ascii"))
    print(f"{args.case} input={len(request['prompt'])} draft={request['draft']} prompt_sha256={EXPECTED[args.case]}")


if __name__ == "__main__":
    main()
