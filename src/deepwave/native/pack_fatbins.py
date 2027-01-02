"""Pack named CUDA .fatbin files into a single deepwave_cuda.dwfb bundle.

Binary layout (little-endian):
  0..8   : magic b"DWFB0001"
  8..12  : uint32 n_mods
  12..16 : uint32 reserved (0)
  16..   : n_mods TOC entries, 48 bytes each:
             char name[32] (NUL-padded)
             uint64 offset (8-byte aligned)
             uint64 size
  payload: aligned raw fatbin bytes (ZERO compression!)

Usage:
  pack_fatbins.py <output.dwfb> name1=path1.fatbin name2=path2.fatbin ...
"""

from __future__ import annotations

import pathlib
import struct
import sys


def main(argv: list[str]) -> int:
    """Pack named fatbin files into the output ``.dwfb`` bundle."""
    if len(argv) < 3:
        sys.stderr.write("usage: pack_fatbins.py <out.dwfb> name=path ...\n")
        return 2
    out_path = pathlib.Path(argv[1])
    entries: list[tuple[str, bytes]] = []
    seen_names: set[str] = set()
    for spec in argv[2:]:
        if "=" not in spec:
            raise ValueError(f"expected name=path, got {spec!r}")
        name, path_s = spec.split("=", 1)
        if not name or len(name.encode("ascii")) >= 32:
            raise ValueError(f"invalid module name: {name!r}")
        if name in seen_names:
            raise ValueError(f"duplicate module name: {name!r}")
        seen_names.add(name)
        data = pathlib.Path(path_s).read_bytes()
        if not data:
            raise ValueError(f"empty fatbin payload for module {name!r}: {path_s}")
        entries.append((name, data))

    n_mods = len(entries)
    header_size = 16 + n_mods * 48
    offset = (header_size + 7) & ~7

    toc = bytearray()
    payload = bytearray()
    for name, data in entries:
        pad = (8 - (len(payload) % 8)) % 8
        payload.extend(b"\x00" * pad)
        cur_off = offset + len(payload)
        name_b = name.encode("ascii").ljust(32, b"\x00")
        toc.extend(name_b)
        toc.extend(struct.pack("<QQ", cur_off, len(data)))
        payload.extend(data)

    buf = bytearray()
    buf.extend(b"DWFB0001")
    buf.extend(struct.pack("<II", n_mods, 0))
    buf.extend(toc)
    buf.extend(b"\x00" * (offset - len(buf)))
    buf.extend(payload)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(buf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
