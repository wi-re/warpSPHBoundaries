"""Serialize accepted shockReflection states for Maple without rounding field data."""

import json
import struct
import sys

import h5py


def exact(value):
    return float(value).as_integer_ratio()


def check_control(data):
    for attributes, expected in (
        (data.attrs, dict(scheme="CRKSPH", mach=2, gamma=1.4, p0=1, rho0=1,
                          shockStart=0.2, wallLayers=16, adaptiveSupportScheme="Owen")),
        (data["config/config"].attrs, dict(dim=1, kernel="B7", dx=0.005, nx=400,
                                           supportMode="KernelMeanSymmetric")),
    ):
        for key, value in expected.items():
            if attributes[key] != value:
                raise ValueError(f"Expected {key}={value} in the registered reflection control")
    kinds = data["combinedKinds"][:].tolist()
    if kinds != [1] * 16 + [0] * 368 + [1] * 16:
        raise ValueError("Unexpected sampled wall layout")
    if len(data["times"]) < 2:
        raise ValueError("Missing accepted frames")
    return kinds


def export(path):
    with h5py.File(path, "r") as data:
        kinds = check_control(data)
        frames = []
        for name in sorted(data["times"]):
            fields = [data[key][name][:].reshape(-1) for key in
                      ("positions", "supports", "densities", "internalEnergies", "velocities")]
            rows = [[exact(value) for value in row] for row in zip(*fields, strict=True)]
            if len(rows) != len(kinds):
                raise ValueError(f"Incomplete frame {name}")
            frames.append([exact(data["times"][name][0]), rows])
        # Serialize the wall coordinate in the precision used for Warp queries.
        kind = {"float32": "f", "float64": "d"}[data["positions"][name].dtype.name]
        face, = struct.unpack(kind, struct.pack(kind, 0.92))
        json.dump([exact(face), frames], sys.stdout, separators=(",", ":"))


if __name__ == "__main__":
    export(sys.argv[1])
