"""Read-only workspace inventory. Do not follow links outside the data tree."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import itertools
import json
import zipfile
from pathlib import Path

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"})
_TABLE = {".csv", ".tsv", ".csv.gz", ".tsv.gz", ".parquet", ".xlsx"}
_TEXT = {".json", ".txt", ".txt.gz", ".md", ".smi", ".smarts", ".soft", ".soft.gz"}
_OMICS = {".h5ad", ".h5", ".mtx", ".mtx.gz", ".gmt", ".gmt.gz"}
_GENOMICS = {
    ".vcf",
    ".vcf.gz",
    ".bed",
    ".bed.gz",
    ".narrowpeak",
    ".narrowpeak.gz",
    ".broadpeak",
    ".broadpeak.gz",
    ".gtf",
    ".gtf.gz",
    ".gff",
    ".gff.gz",
    ".gff3",
    ".gff3.gz",
    ".fa",
    ".fa.gz",
    ".fasta",
    ".fasta.gz",
    ".faa",
    ".faa.gz",
    ".fna",
    ".fna.gz",
    ".fq",
    ".fq.gz",
    ".fastq",
    ".fastq.gz",
    ".fai",
}
_FASTA = {".fa", ".fa.gz", ".fasta", ".fasta.gz", ".faa", ".faa.gz", ".fna", ".fna.gz"}
_FASTQ = {".fq", ".fq.gz", ".fastq", ".fastq.gz"}
_TAB_GENOMICS = {
    ".bed",
    ".bed.gz",
    ".narrowpeak",
    ".narrowpeak.gz",
    ".broadpeak",
    ".broadpeak.gz",
    ".gtf",
    ".gtf.gz",
    ".gff",
    ".gff.gz",
    ".gff3",
    ".gff3.gz",
    ".fai",
}


def _files(root: Path | str) -> list[Path]:
    root = Path(root)
    return sorted(
        (p for p in root.rglob("*") if not p.is_symlink() and p.is_file()),
        key=lambda p: p.relative_to(root).as_posix(),
    )


def scan_image_files(data_dir: Path | str) -> list[str]:
    data_dir = Path(data_dir)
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
    if ext in _OMICS:
        return "omics"
    if ext in _GENOMICS:
        return "genomics"
    return "text" if ext in _TEXT else "binary"


def _bounded_row(row, chars: int) -> list[str]:
    left, sample = chars, []
    for cell in row:
        if left <= 0:
            break
        text = "" if cell is None else str(cell)
        sample.append(text[:left])
        left -= len(text) + 1
    return sample


_MAX_H5_SCAN = 200
_MAX_H5_OPENS = 64


def _inspect_hdf5(p: Path) -> dict:
    import h5py

    truncated = False

    def _hard_child(grp, name: str):
        if not isinstance(name, str) or not name or "/" in name:
            return None
        try:
            link = grp.get(name, getlink=True)
        except (KeyError, ValueError, RuntimeError):
            return None
        if not isinstance(link, h5py.HardLink):
            return None
        try:
            return grp.get(name)
        except (KeyError, ValueError, RuntimeError):
            return None

    def _bounded_keys(grp, cap: int) -> tuple[list[str], int, bool]:
        total = len(grp)
        names = list(itertools.islice(grp.keys(), _MAX_H5_SCAN))
        hit_scan = total > _MAX_H5_SCAN
        names.sort()
        clipped = hit_scan or len(names) > cap
        return names[:cap], total, clipped

    def _dataset_len(obj) -> int | None:
        if isinstance(obj, h5py.Dataset):
            return int(obj.shape[0]) if obj.shape else None
        if isinstance(obj, h5py.Group):
            for sub in ("codes", "values", "indices"):
                child = _hard_child(obj, sub)
                if isinstance(child, h5py.Dataset) and child.shape:
                    return int(child.shape[0])
        return None

    def _axis_meta(f, name: str) -> tuple[int | None, list[str]]:
        nonlocal truncated
        grp = _hard_child(f, name)
        if grp is None:
            return None, []
        if isinstance(grp, h5py.Dataset):
            all_cols = [str(c) for c in (grp.dtype.names or ())]
            if len(all_cols) > 50:
                truncated = True
            return (int(grp.shape[0]) if grp.shape else None), all_cols[:50]
        if not isinstance(grp, h5py.Group):
            return None, []

        idx_key = grp.attrs.get("_index", "_index")
        if isinstance(idx_key, bytes):
            idx_key = idx_key.decode("utf-8", errors="replace")
        if not isinstance(idx_key, str) or "/" in idx_key:
            idx_key = "_index"

        col_order = grp.attrs.get("column-order")
        cols_clipped = False
        if col_order is not None and not isinstance(col_order, h5py.Empty):
            if isinstance(col_order, (str, bytes)):
                seq = [col_order]
            else:
                try:
                    seq = list(col_order)
                except TypeError:
                    seq = []
            raw_cols = [
                c.decode("utf-8", errors="replace") if isinstance(c, bytes) else str(c)
                for c in seq
            ]
            cols_clipped = len(raw_cols) > 50
            cols = raw_cols[:50]
        else:
            scanned, total, hit = _bounded_keys(grp, _MAX_H5_SCAN)
            filtered = [k for k in scanned if k != idx_key]
            cols_clipped = hit or len(filtered) > 50
            cols = filtered[:50]
        if cols_clipped:
            truncated = True

        idx_obj = _hard_child(grp, idx_key)
        if idx_obj is not None:
            n = _dataset_len(idx_obj)
            if n is not None:
                return n, cols
        opened = 0
        for k in itertools.islice(grp.keys(), _MAX_H5_OPENS):
            opened += 1
            child = _hard_child(grp, k)
            if child is None:
                continue
            n = _dataset_len(child)
            if n is not None:
                return n, cols
        if len(grp) > opened:
            truncated = True
        return None, cols

    with h5py.File(p, "r") as f:
        top_keys, total_top, top_clipped = _bounded_keys(f, 50)
        if top_clipped:
            truncated = True
        obs_hard = _hard_child(f, "obs")
        var_hard = _hard_child(f, "var")
        is_anndata = p.suffix.lower() == ".h5ad" or (obs_hard is not None and var_hard is not None)
        if not is_anndata:
            summary = {}
            for k in top_keys:
                try:
                    link = f.get(k, getlink=True)
                except (KeyError, ValueError, RuntimeError):
                    continue
                if not isinstance(link, h5py.HardLink):
                    summary[k] = {"kind": type(link).__name__}
                    continue
                obj = _hard_child(f, k)
                if isinstance(obj, h5py.Dataset):
                    shape = [int(v) for v in obj.shape] if obj.shape is not None else None
                    summary[k] = {"kind": "dataset", "shape": shape, "dtype": str(obj.dtype)}
                elif isinstance(obj, h5py.Group):
                    sub_keys, sub_total, sub_clipped = _bounded_keys(obj, 20)
                    if sub_clipped:
                        truncated = True
                    summary[k] = {"kind": "group", "keys": sub_keys, "key_count": sub_total}
                elif obj is not None:
                    summary[k] = {"kind": type(obj).__name__}
            return {
                "hdf5_keys": top_keys,
                "hdf5_key_count": total_top,
                "hdf5_summary": summary,
                "_truncated": truncated,
            }

        n_obs, obs_cols = _axis_meta(f, "obs")
        n_vars, var_cols = _axis_meta(f, "var")
        x_obj = _hard_child(f, "X")
        x_encoding = None
        x_shape = None
        if isinstance(x_obj, h5py.Dataset):
            x_encoding = "dense"
            x_shape = [int(v) for v in x_obj.shape] if x_obj.shape is not None else None
        elif isinstance(x_obj, h5py.Group):
            enc = x_obj.attrs.get("encoding-type", "sparse")
            x_encoding = enc.decode("utf-8", errors="replace") if isinstance(enc, bytes) else str(enc)
            sh = x_obj.attrs.get("shape")
            x_shape = [int(v) for v in sh] if sh is not None else None

        layers: list[str] = []
        layers_grp = _hard_child(f, "layers")
        if isinstance(layers_grp, h5py.Group):
            layers, _, layers_clipped = _bounded_keys(layers_grp, 20)
            truncated |= layers_clipped

        obsm: list[str] = []
        obsm_grp = _hard_child(f, "obsm")
        if isinstance(obsm_grp, h5py.Group):
            obsm, _, obsm_clipped = _bounded_keys(obsm_grp, 20)
            truncated |= obsm_clipped

        return {
            "n_obs": n_obs,
            "n_vars": n_vars,
            "has_X": x_obj is not None,
            "x_encoding": x_encoding,
            "x_shape": x_shape,
            "layers": layers,
            "obsm": obsm,
            "obs_columns": obs_cols,
            "var_columns": var_cols,
            "has_raw": _hard_child(f, "raw") is not None,
            "_truncated": truncated,
        }


def _inspect_xlsx(p: Path, rows: int, limit: int, chars: int) -> dict:
    from openpyxl import load_workbook

    max_archive_bytes = min(max(limit * 256, 1024), 16 * 1024 * 1024)
    max_shared_strings = min(max(limit * 64, 512), 4 * 1024 * 1024)
    with zipfile.ZipFile(p, "r") as zf:
        infos = zf.infolist()
        total_uncompressed = sum(info.file_size for info in infos)
        shared_bytes = sum(
            info.file_size for info in infos if info.filename.lower().endswith("sharedstrings.xml")
        )
    if total_uncompressed > max_archive_bytes or shared_bytes > max_shared_strings:
        return {
            "workbook_uncompressed_bytes": total_uncompressed,
            "shared_strings_bytes": shared_bytes,
            "skipped_reason": "workbook_exceeds_uncompressed_limit",
            "_truncated": True,
        }

    wb = load_workbook(p, read_only=True, data_only=True)
    try:
        names = list(wb.sheetnames)
        columns: list[str] = []
        samples: list[list[str]] = []
        if names:
            ws = wb[names[0]]
            it = ws.iter_rows(values_only=True)
            header = next(it, None)
            if header is not None:
                columns = ["" if c is None else str(c)[:chars] for c in header]
            for _, row in zip(range(rows), it):
                samples.append(_bounded_row(row, chars))
        return {
            "sheets": names[:20],
            "sheet_count": len(names),
            "columns": columns,
            "column_count": len(columns),
            "sample_rows": samples,
            "_truncated": len(names) > 20,
        }
    finally:
        wb.close()


def _read_bounded_text(p: Path, compressed: bool, limit: int) -> tuple[bytes, str]:
    with (gzip.open if compressed else open)(p, "rb") as stream:
        raw = stream.read(limit)
    return raw, raw.decode("utf-8-sig", errors="replace")


def _parse_fastq_head(text: str, is_cut: bool) -> dict:
    lines = text.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    headers: list[str] = []
    first_len: int | None = None
    first_complete = False
    i = 0
    n = len(lines)
    malformed = False
    while i < n:
        if not lines[i].startswith("@"):
            malformed = True
            break
        hdr = lines[i][1:].strip()[:80]
        i += 1
        seq_len = 0
        saw_plus = False
        while i < n:
            if lines[i].startswith("+"):
                saw_plus = True
                i += 1
                break
            seq_len += len(lines[i].strip())
            i += 1
        if not saw_plus:
            break
        if seq_len == 0:
            if i < n and lines[i].strip() == "":
                i += 1
            elif i < n:
                malformed = True
                break
        else:
            qual_len = 0
            while i < n and qual_len < seq_len:
                qual_len += len(lines[i].strip())
                i += 1
            if qual_len != seq_len:
                break
        headers.append(hdr)
        if not first_complete:
            first_len = seq_len
            first_complete = True
    return {
        "sample_headers": headers[:10],
        "records_in_head": len(headers) if not malformed else None,
        "first_read_length": first_len if (first_complete and not malformed) else None,
        "_truncated": is_cut or len(headers) > 10,
    }


def _inspect(p: Path, ext: str, size: int, rows: int, limit: int, chars: int) -> dict:
    if ext == ".parquet":
        from pyarrow.parquet import ParquetFile

        with ParquetFile(p) as parquet:
            return {"row_count": parquet.metadata.num_rows, "columns": parquet.schema.names}
    if ext == ".xlsx":
        return _inspect_xlsx(p, rows, limit, chars)
    if ext in (".h5ad", ".h5"):
        return _inspect_hdf5(p)
    if ext in IMAGE_EXTENSIONS:
        from PIL import Image

        with Image.open(p) as im:
            return {"width": im.width, "height": im.height, "mode": im.mode, "format": im.format}
    if ext not in _TABLE | _TEXT | _OMICS | _GENOMICS:
        return {}
    compressed = ext.endswith(".gz")
    if ext in (".mtx", ".mtx.gz"):
        mtx_limit = min(limit, 8192)
        raw, text = _read_bounded_text(p, compressed, mtx_limit)
        is_cut = len(raw) == mtx_limit and (compressed or size > mtx_limit)
        lines = text.splitlines(keepends=True)
        header = lines[0].strip() if lines else ""
        out: dict = {"matrix_header": header[:120], "_truncated": is_cut}
        for line in lines[1:]:
            stripped = line.strip()
            if not stripped or stripped.startswith("%"):
                continue
            dims_cut = is_cut and not line.endswith(("\n", "\r"))
            dims = stripped.split()
            if not dims_cut and len(dims) >= 2 and all(tok.isdigit() for tok in dims[:2]):
                out["n_rows"] = int(dims[0])
                out["n_cols"] = int(dims[1])
                if len(dims) >= 3 and dims[2].isdigit():
                    out["nnz"] = int(dims[2])
            break
        return out
    raw, text = _read_bounded_text(p, compressed, limit)
    is_cut = len(raw) == limit and (compressed or size > limit)
    if ext in _TEXT:
        return {"head": text, "_truncated": is_cut}
    if ext in (".gmt", ".gmt.gz"):
        sets: list[dict] = []
        set_count = 0
        sample_cap = min(rows, 10)
        name_cap = min(chars, 80)
        name_clipped = False
        for line in io.StringIO(text, newline=""):
            ended = line.endswith(("\n", "\r")) or not is_cut
            clean = line.rstrip("\r\n")
            if not clean.strip() or not ended:
                continue
            parts = clean.split("\t")
            if len(parts) >= 2:
                set_count += 1
                if len(sets) < sample_cap and name_cap > 0:
                    raw_name = parts[0]
                    if len(raw_name) > name_cap:
                        name_clipped = True
                    genes = [g for g in parts[2:] if g.strip()]
                    sets.append({"name": raw_name[:name_cap], "gene_count": len(genes)})
        return {
            "set_count_in_head": set_count,
            "sample_sets": sets,
            "_truncated": is_cut or set_count > sample_cap or name_clipped or (set_count > 0 and name_cap == 0),
        }
    if ext == ".bed" and raw.startswith(b"\x6c\x1b\x01"):
        return {"binary_format": "plink_bed"}
    if ext in (".vcf", ".vcf.gz"):
        raw_lines = text.splitlines(keepends=True)
        info_ids: list[str] = []
        fmt_ids: list[str] = []
        contig_count = 0
        columns: list[str] = []
        chrom_complete = False
        samples: list[list[str]] = []
        info_clipped = False
        fmt_clipped = False
        for line in raw_lines:
            ended = line.endswith(("\n", "\r")) or not is_cut
            clean = line.rstrip("\r\n")
            if clean.startswith("##INFO=<ID="):
                if not ended:
                    info_clipped = True
                elif len(info_ids) < 50:
                    info_ids.append(clean.split("ID=", 1)[1].split(",", 1)[0])
                else:
                    info_clipped = True
            elif clean.startswith("##FORMAT=<ID="):
                if not ended:
                    fmt_clipped = True
                elif len(fmt_ids) < 30:
                    fmt_ids.append(clean.split("ID=", 1)[1].split(",", 1)[0])
                else:
                    fmt_clipped = True
            elif clean.startswith("##contig=<"):
                contig_count += 1
            elif clean.startswith("#CHROM"):
                if ended:
                    columns = clean.lstrip("#").split("\t")
                    chrom_complete = True
            elif clean and not clean.startswith("#") and len(samples) < rows and ended:
                samples.append(_bounded_row(clean.split("\t"), chars))
        return {
            "columns": columns,
            "column_count": len(columns) if chrom_complete else None,
            "sample_count": max(0, len(columns) - 9) if chrom_complete else None,
            "info_fields": info_ids,
            "format_fields": fmt_ids,
            "contig_count": contig_count if chrom_complete else None,
            "sample_rows": samples,
            "_truncated": is_cut or info_clipped or fmt_clipped or not chrom_complete,
        }
    if ext in _FASTA:
        raw_lines = text.splitlines(keepends=True)
        headers: list[str] = []
        first_len = 0
        seen_first = False
        first_complete = False
        for line in raw_lines:
            ended = line.endswith(("\n", "\r")) or not is_cut
            clean = line.rstrip("\r\n")
            if clean.startswith(">"):
                if ended:
                    headers.append(clean[1:].strip()[:80])
                if seen_first:
                    first_complete = True
                else:
                    seen_first = True
            elif seen_first and not first_complete:
                first_len += len(clean.strip())
        if seen_first and not is_cut:
            first_complete = True
        return {
            "sample_headers": headers[:10],
            "headers_in_head": len(headers),
            "first_seq_length": first_len if first_complete else None,
            "_truncated": is_cut or len(headers) > 10,
        }
    if ext in _FASTQ:
        return _parse_fastq_head(text, is_cut)
    if ext in _TAB_GENOMICS:
        raw_lines = text.splitlines(keepends=True)
        complete_lines = [
            l.rstrip("\r\n")
            for l in raw_lines
            if l.strip()
            and not l.startswith(("#", "track ", "browser "))
            and (l.endswith(("\n", "\r")) or not is_cut)
        ]
        samples = [_bounded_row(l.split("\t"), chars) for l in complete_lines[:rows]]
        col_count = len(complete_lines[0].split("\t")) if complete_lines else (None if is_cut else 0)
        return {"column_count": col_count, "sample_rows": samples, "_truncated": is_cut}
    buf = io.StringIO(text, newline="")
    reader = csv.reader(buf, delimiter="\t" if ext.startswith(".tsv") else ",")
    columns = next(reader, [])
    header_cut = len(raw) == limit and buf.tell() == len(text) and (compressed or size > limit)
    samples = [_bounded_row(row, chars) for _, row in zip(range(rows), reader)]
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
    data_dir: Path | str,
    *,
    max_files: int = 100,
    max_sample_rows: int = 5,
    max_text_bytes: int = 65536,
    max_row_chars: int = 2000,
    skip_hidden: bool = False,
) -> dict:
    if any(type(n) is not int or n < 0 for n in (max_files, max_sample_rows, max_text_bytes, max_row_chars)):
        raise ValueError("inspection limits must be non-negative integers")
    data_dir = Path(data_dir)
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
            if entry.pop("_truncated", False):
                truncated = True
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
        **{
            f"has_{name}": name in modalities
            for name in ("images", "text", "tables", "omics", "genomics", "binary")
        },
    }
    # Default json.dumps escapes non-ASCII, so its character count is a byte count.
    size = len(json.dumps(report))
    for entry in reversed(files):
        if size <= 50_000:
            break
        for key in (
            "head",
            "sample_rows",
            "columns",
            "hdf5_summary",
            "sample_headers",
            "sample_sets",
            "obs_columns",
            "var_columns",
            "info_fields",
            "format_fields",
            "sheets",
            "hdf5_keys",
        ):
            if key in entry:
                size -= len(json.dumps({key: entry.pop(key)}))
                report["truncated"] = True
    for items in (files, report["image_files"]):
        while size > 50_000 and items:
            size -= len(json.dumps(items.pop())) + (2 if items else 0)
            report["truncated"] = True
    return report


def hash_directory(data_dir: Path | str) -> dict[str, str]:
    data_dir = Path(data_dir)
    hashes = {}
    for p in _files(data_dir):
        with p.open("rb") as stream:
            hashes[p.relative_to(data_dir).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes
