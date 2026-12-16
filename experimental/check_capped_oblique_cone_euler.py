"""Check reflection and complementary apertures in the offline cone references."""

import argparse
import csv
from pathlib import Path

import mpmath as mp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    mp.mp.dps = 45
    with args.source.open() as stream:
        references = {
            row["geometry"]: mp.mpf(row["reference"])
            for row in csv.DictReader(stream)
            if row["kernel"] == "geometry" and row["term"] == "oblique-cone"
        }

    # The support sphere contains the entire cylinder in this fixture.
    # Its volume is pi (3/8)^2 (3/4).
    mixed = references["mixed"]
    reflected = references["reflected"]
    complement = references["complement"]
    if min(mixed, reflected, complement) <= 0:
        raise ArithmeticError("the tilted gates must contain nonzero volume")
    errors = {
        "reflection": abs(mixed - reflected),
        "complement": abs(mixed + complement - 27 * mp.pi / 256),
    }
    for name, error in errors.items():
        if error > mp.mpf("1e-25"):
            raise ArithmeticError(f"cone {name} failed with absolute error {error}")
        print(f"Cone {name} absolute error {mp.nstr(error, 6)}")


if __name__ == "__main__":
    main()
