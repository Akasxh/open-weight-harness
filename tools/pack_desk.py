"""Build the offline browser download. Run from the source root with Python 3.12."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from wsp_studio.desk import contents
from wsp_studio.version import VERSION


def pack(folder: Path) -> Path:
    files = contents()
    directory = f"open-weight-harness-desk-{VERSION}"
    license_path = Path(__file__).resolve().parents[1] / "LICENSE"
    files["LICENSE"] = license_path.read_bytes()
    path = folder / f"{directory}.zip"
    with ZipFile(path, "x") as archive:
        for name, data in sorted(files.items()):
            entry = ZipInfo(f"{directory}/{name}", (2020, 2, 2, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    with ZipFile(path) as archive:
        if len(archive.infolist()) != len(files) or any(
            archive.read(f"{directory}/{name}") != data for name, data in files.items()
        ):
            raise ValueError("Archive content mismatch")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="Existing output directory")
    archive = pack(parser.parse_args().destination)
    print(f"{sha256(archive.read_bytes()).hexdigest()}  {archive.name}")
