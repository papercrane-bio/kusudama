"""Read-only workspace inventory. Do not follow links outside the data tree."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"})
_TABLE = {".csv", ".tsv", ".csv.gz", ".tsv.gz", ".parquet"}
_TEXT = {".json", ".txt", ".txt.gz", ".md", ".smi", ".smarts"}


def _files(root: Path) -> list[Path]:
    return sorted(
        (p for p in root.rglob("*") if not p.is_symlink() and p.is_file()),
        key=lambda p: p.relative_to(root).as_posix(),
    )


def scan_image_files(data_dir: Path) -> list[str]:
    return [
        p.relative_to(data_dir).as_posix() for p in _files(data_dir) if p.suffix.lower() in IMAGE_EXTENSIONS
    ]


def _extension(p: Path) -> str:
    ext = p.suffix.lower()
    return Path(p.stem).suffix.lower() + ext if ext == ".gz" else ext


def _modality(ext: str) -> str:
    if ext in IMAGE_EXTENSIONS:
        return "images"
    if ext in _TABLE:
        return "tables"
    return "text" if ext in _TEXT else "binary"


def _inspect(p: Path, ext: str, size: int, rows: int, limit: int, chars: int) -> dict:
    if ext == ".parquet":
        from pyarrow.parquet import ParquetFile

        with ParquetFile(p) as parquet:
            return {"row_count": parquet.metadata.num_rows, "columns": parquet.schema.names}
    if ext in IMAGE_EXTENSIONS:
        from PIL import Image

        with Image.open(p) as im:
            return {"width": im.width, "height": im.height, "mode": im.mode, "format": im.format}
    if ext not in _TABLE | _TEXT:
        return {}
    compressed = ext.endswith(".gz")
    with (gzip.open if compressed else open)(p, "rb") as stream:
        raw = stream.read(limit)
    text = raw.decode("utf-8-sig", errors="replace")
    if ext in _TEXT:
        return {"head": text}
    buf = io.StringIO(text, newline="")
    reader = csv.reader(buf, delimiter="\t" if ext.startswith(".tsv") else ",")
    columns = next(reader, [])
    header_cut = len(raw) == limit and buf.tell() == len(text) and (compressed or size > limit)
    samples = []
    for _, row in zip(range(rows), reader):
        # Count delimiters against the row budget, too, even for empty fields.
        left, sample = chars, []
        for cell in row:
            if left <= 0:
                break
            sample.append(cell[:left])
            left -= len(cell) + 1
        samples.append(sample)
    count = None
    if not compressed and size <= 10 * 1024 * 1024:
        with p.open(encoding="utf-8", errors="replace") as lines:
            count = max(0, sum(1 for _ in lines) - 1)
    return {
        "columns": columns,
        "column_count": None if header_cut else len(columns),
        "sample_rows": samples,
        "row_count": count,
    }


def inspect_workspace(
    data_dir: Path,
    *,
    max_files: int = 100,
    max_sample_rows: int = 5,
    max_text_bytes: int = 65536,
    max_row_chars: int = 2000,
    skip_hidden: bool = False,
) -> dict:
    if any(type(n) is not int or n < 0 for n in (max_files, max_sample_rows, max_text_bytes, max_row_chars)):
        raise ValueError("inspection limits must be non-negative integers")
    paths = _files(data_dir)
    if skip_hidden:
        paths = [
            p
            for p in paths
            if not any(part.startswith(".") for part in p.relative_to(data_dir).parts)
        ]
    images = [p.relative_to(data_dir).as_posix() for p in paths if p.suffix.lower() in IMAGE_EXTENSIONS]
    modalities = sorted({_modality(_extension(p)) for p in paths})
    files = []
    truncated = len(paths) > max_files or len(images) > 50
    for p in paths[:max_files]:
        ext, size = _extension(p), p.stat().st_size
        entry = {"path": p.relative_to(data_dir).as_posix(), "size_bytes": size, "extension": ext}
        try:
            entry.update(_inspect(p, ext, size, max_sample_rows, max_text_bytes, max_row_chars))
            if "head" in entry and len(entry["head"]) > 2000:
                entry["head"] = entry["head"][:2000]
                truncated = True
            if "columns" in entry:
                if "column_count" not in entry:
                    entry["column_count"] = len(entry["columns"])
                truncated |= entry["column_count"] is None or entry["column_count"] > 50
                entry["columns"] = entry["columns"][:50]
        except Exception as exc:  # Header readers raise format-specific exceptions.
            entry["error"] = type(exc).__name__  # exception messages can contain host paths
        files.append(entry)
    report = {
        "files": files,
        "total_files": len(paths),
        "truncated": truncated,
        "image_files": images[:50],
        "image_count": len(images),
        "modalities": modalities,
        **{f"has_{name}": name in modalities for name in ("images", "text", "tables", "binary")},
    }
    # Default json.dumps escapes non-ASCII, so its character count is a byte count.
    size = len(json.dumps(report))
    for entry in reversed(files):
        if size <= 50_000:
            break
        for key in ("head", "sample_rows", "columns"):
            if key in entry:
                size -= len(json.dumps({key: entry.pop(key)}))
                report["truncated"] = True
    for items in (files, report["image_files"]):
        while size > 50_000 and items:
            size -= len(json.dumps(items.pop())) + (2 if items else 0)
            report["truncated"] = True
    return report


def hash_directory(data_dir: Path) -> dict[str, str]:
    hashes = {}
    for p in _files(data_dir):
        with p.open("rb") as stream:
            hashes[p.relative_to(data_dir).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes
