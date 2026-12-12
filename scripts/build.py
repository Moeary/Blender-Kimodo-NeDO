"""Build a reproducible Blender extension ZIP with the manifest at its root."""
import hashlib
from pathlib import Path
import sys
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "kimodo_nedo"


def build(destination):
    metadata = tomllib.loads((SOURCE / "blender_manifest.toml").read_text(encoding="utf8"))
    version = metadata["version"]
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / f"{metadata['id']}-{version}.zip"
    with zipfile.ZipFile(target, "w") as package:
        for p in sorted(SOURCE.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            if p.suffix not in {".py", ".toml", ".json", ".bvh", ".txt"} or p.is_symlink():
                raise ValueError(f"Unexpected package file: {p.name}")
            data = p.read_bytes().replace(b"\r\n", b"\n")
            if p.suffix == ".py":
                compile(data, str(p), "exec")
            info = zipfile.ZipInfo(p.relative_to(SOURCE).as_posix())
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            package.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_suffix(".zip.sha256").write_text(f"{digest}  {target.name}\n", encoding="ascii", newline="\n")
    print(target.name, digest)
    return target


if __name__ == "__main__":
    build(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "dist")
