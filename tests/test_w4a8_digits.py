"""Check every bit pattern independently of the device LUT generator."""

import re
from pathlib import Path


def test_signed_base8_digit_identity():
    header = (Path(__file__).parents[1] / "ascendc/w4a8_lut.hpp").read_text()
    body = header.split("kW4A8DigitLut[6][256] = {")[1].split("};")[0]
    codes = [int(x) for x in re.findall(r"\d+", body)]
    assert len(codes) == 6 * 256
    twice = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)
    for byte in range(256):
        planes = codes[byte::256]
        if byte & 127 == 127:
            assert planes == [0] * 6
            continue
        if byte == 128:
            assert planes == [8] * 6
        exponent, fraction = divmod(byte & 127, 8)
        expected = (8 + fraction) << (exponent - 1) if exponent else fraction
        value = sum(twice[c] << (3 * p) for p, c in enumerate(planes))
        assert value == (-expected if byte >= 128 else expected)
