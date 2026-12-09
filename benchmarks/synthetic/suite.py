"""Independently authored 12-task small-molecule preclinical pharmacology holdout suite.

Every task generates deterministic, realistic synthetic assay data from a fixed seed,
separates solver-visible inputs from controller-side grading specs, and computes both
ground-truth reference answers and documented naive-method trap answers directly from
the materialized files on disk.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import statistics
import struct
import tempfile
import zlib
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Callable

DEFAULT_SEED = 20261208

REQUIRED_STAGES = (
    "S1_disease_model",
    "S2_screening_hit_confirmation",
    "S3_drug_response_pharmacogenomics",
    "S5_causal_target_validation",
    "S6_moa_pharmacodynamics",
    "S7_compound_target_engagement",
    "S8_developability_safety",
    "S9_translational_efficacy",
)


# ---------------------------------------------------------------------------
# Pure-stdlib deterministic helpers (RNG, stats, linear algebra, PNG codec)
# ---------------------------------------------------------------------------


def _task_rng(seed: int, task_id: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{task_id}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def _median(xs: list[float]) -> float:
    return float(statistics.median(xs))


def _sd(xs: list[float]) -> float:
    return float(statistics.stdev(xs)) if len(xs) > 1 else 0.0


def _geomean(xs: list[float]) -> float:
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def _quantile(xs: list[float], q: float) -> float:
    s = sorted(xs)
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    frac = pos - lo
    return float(s[lo] * (1.0 - frac) + s[hi] * frac)


def _pearson(xs: list[float], ys: list[float]) -> float:
    mx = _mean(xs)
    my = _mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return 0.0
    return num / (dx * dy)


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    """Gauss-Jordan elimination with partial pivoting for small dense systems."""
    n = len(b)
    mat = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(mat[r][col]))
        mat[col], mat[piv] = mat[piv], mat[col]
        denom = mat[col][col]
        if abs(denom) < 1e-12:
            denom = 1e-12
        inv = 1.0 / denom
        for c in range(col, n + 1):
            mat[col][c] *= inv
        for r in range(n):
            if r != col:
                factor = mat[r][col]
                if factor != 0.0:
                    for c in range(col, n + 1):
                        mat[r][c] -= factor * mat[col][c]
    return [mat[i][n] for i in range(n)]


def _ols_fit(x_rows: list[list[float]], y: list[float]) -> tuple[list[float], list[float]]:
    """Ordinary least squares returning (beta, residuals)."""
    p = len(x_rows[0])
    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    for row, yi in zip(x_rows, y):
        for j in range(p):
            rj = row[j]
            xty[j] += rj * yi
            for k in range(p):
                xtx[j][k] += rj * row[k]
    beta = _solve_linear_system(xtx, xty)
    residuals = [
        yi - sum(b * v for b, v in zip(beta, row))
        for row, yi in zip(x_rows, y)
    ]
    return beta, residuals


def _partial_corr(x: list[float], y: list[float], cov_rows: list[list[float]]) -> float:
    _, rx = _ols_fit(cov_rows, x)
    _, ry = _ols_fit(cov_rows, y)
    return _pearson(rx, ry)


def _welch_t(xs: list[float], ys: list[float]) -> float:
    mx, my = _mean(xs), _mean(ys)
    vx = statistics.variance(xs) if len(xs) > 1 else 0.0
    vy = statistics.variance(ys) if len(ys) > 1 else 0.0
    se = math.sqrt(vx / len(xs) + vy / len(ys))
    return (mx - my) / se if se > 1e-12 else 0.0


def _log_interp_crossing(
    doses: list[float],
    values: list[float],
    target: float,
    *,
    decreasing: bool = True,
) -> float | None:
    """Interpolate concentration where a curve crosses `target` on log10(dose) axis."""
    pairs = sorted(zip(doses, values), key=lambda p: p[0])
    for i in range(len(pairs) - 1):
        d1, v1 = pairs[i]
        d2, v2 = pairs[i + 1]
        if d1 <= 0.0 or d2 <= 0.0:
            continue
        crossed = (v1 >= target >= v2) if decreasing else (v1 <= target <= v2)
        if crossed:
            if abs(v2 - v1) < 1e-12:
                return d1
            frac = (target - v1) / (v2 - v1)
            log_d = math.log10(d1) + frac * (math.log10(d2) - math.log10(d1))
            return 10.0 ** log_d
    return None


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]], delimiter: str = ",") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter=delimiter, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path, delimiter: str = ",") -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter=delimiter))


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=False) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Minimal 5x7 bitmap font & pure-Python RGB PNG codec / microscopy canvas
# ---------------------------------------------------------------------------

_FONT_5X7: dict[str, tuple[str, ...]] = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00001", "01110"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    ":": ("00000", "00100", "00100", "00000", "00100", "00100", "00000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
    ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
    "|": ("00100", "00100", "00100", "00100", "00100", "00100", "00100"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    "=": ("00000", "00000", "11111", "00000", "11111", "00000", "00000"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}


class _RGBCanvas:
    def __init__(self, width: int, height: int, bg: tuple[int, int, int] = (0, 0, 0)) -> None:
        self.width = width
        self.height = height
        r, g, b = bg
        row = bytes((r, g, b)) * width
        self.buf = bytearray(row * height)

    def fill_rect(self, x0: int, y0: int, x1: int, y1: int, rgb: tuple[int, int, int]) -> None:
        x0 = max(0, x0)
        y0 = max(0, y0)
        x1 = min(self.width, x1)
        y1 = min(self.height, y1)
        if x1 <= x0 or y1 <= y0:
            return
        span = bytes(rgb) * (x1 - x0)
        stride = self.width * 3
        for y in range(y0, y1):
            start = y * stride + x0 * 3
            self.buf[start : start + len(span)] = span

    def draw_border(self, x0: int, y0: int, x1: int, y1: int, rgb: tuple[int, int, int]) -> None:
        self.fill_rect(x0, y0, x1, y0 + 1, rgb)
        self.fill_rect(x0, y1 - 1, x1, y1, rgb)
        self.fill_rect(x0, y0, x0 + 1, y1, rgb)
        self.fill_rect(x1 - 1, y0, x1, y1, rgb)

    def draw_text(
        self,
        x: int,
        y: int,
        text: str,
        rgb: tuple[int, int, int],
        scale: int = 2,
    ) -> None:
        cursor_x = x
        for ch in text.upper():
            glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
            for gy, row_bits in enumerate(glyph):
                for gx, bit in enumerate(row_bits):
                    if bit == "1":
                        self.fill_rect(
                            cursor_x + gx * scale,
                            y + gy * scale,
                            cursor_x + (gx + 1) * scale,
                            y + (gy + 1) * scale,
                            rgb,
                        )
            cursor_x += 6 * scale

    def add_gaussian_blob(
        self,
        cx: float,
        cy: float,
        sigma: float,
        amp_rgb: tuple[float, float, float],
        clip: tuple[int, int, int, int],
    ) -> None:
        x0_c, y0_c, x1_c, y1_c = clip
        rad = int(math.ceil(sigma * 2.8))
        x_start = max(x0_c, int(cx) - rad)
        x_end = min(x1_c, int(cx) + rad + 1)
        y_start = max(y0_c, int(cy) - rad)
        y_end = min(y1_c, int(cy) + rad + 1)
        inv_2s2 = 1.0 / (2.0 * sigma * sigma)
        ar, ag, ab = amp_rgb
        stride = self.width * 3
        buf = self.buf
        for y in range(y_start, y_end):
            dy2 = (y - cy) * (y - cy)
            row_off = y * stride
            for x in range(x_start, x_end):
                dx = x - cx
                w = math.exp(-(dx * dx + dy2) * inv_2s2)
                if w < 0.015:
                    continue
                idx = row_off + x * 3
                if ar > 0.0:
                    val = buf[idx] + int(ar * w)
                    buf[idx] = 255 if val > 255 else val
                if ag > 0.0:
                    val = buf[idx + 1] + int(ag * w)
                    buf[idx + 1] = 255 if val > 255 else val
                if ab > 0.0:
                    val = buf[idx + 2] + int(ab * w)
                    buf[idx + 2] = 255 if val > 255 else val

    def draw_brightfield_tile_bg(
        self,
        clip: tuple[int, int, int, int],
        rng: random.Random,
    ) -> None:
        x0, y0, x1, y1 = clip
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        max_r2 = (0.5 * (x1 - x0)) ** 2 + (0.5 * (y1 - y0)) ** 2
        stride = self.width * 3
        buf = self.buf
        for y in range(y0, y1):
            dy2 = (y - cy) ** 2
            row_off = y * stride
            for x in range(x0, x1):
                r2 = (x - cx) ** 2 + dy2
                vig = 16.0 * (r2 / max_r2)
                grain = rng.randint(-3, 3)
                base = int(218 - vig + grain)
                r_v = max(0, min(255, base - 2))
                g_v = max(0, min(255, base))
                b_v = max(0, min(255, base - 5))
                idx = row_off + x * 3
                buf[idx] = r_v
                buf[idx + 1] = g_v
                buf[idx + 2] = b_v

    def draw_brightfield_spheroid(
        self,
        cx: float,
        cy: float,
        radius: float,
        core_dark: float,
        clip: tuple[int, int, int, int],
        rng: random.Random,
    ) -> None:
        x0_c, y0_c, x1_c, y1_c = clip
        outer = int(math.ceil(radius * 1.18))
        x_start = max(x0_c, int(cx) - outer)
        x_end = min(x1_c, int(cx) + outer + 1)
        y_start = max(y0_c, int(cy) - outer)
        y_end = min(y1_c, int(cy) + outer + 1)
        stride = self.width * 3
        buf = self.buf
        for y in range(y_start, y_end):
            dy = y - cy
            row_off = y * stride
            for x in range(x_start, x_end):
                dx = x - cx
                dist = math.sqrt(dx * dx + dy * dy) / radius
                if dist > 1.18:
                    continue
                idx = row_off + x * 3
                if dist <= 0.94:
                    # Smoothly darkening compact 3D cell mass toward dense core
                    t = dist / 0.94
                    shade = core_dark + (124.0 - core_dark) * (t ** 1.7)
                    tex = rng.randint(-6, 6)
                    val = max(32, min(145, int(shade + tex)))
                    buf[idx] = val
                    buf[idx + 1] = val + 2 if val < 253 else 255
                    buf[idx + 2] = max(0, val - 3)
                elif dist <= 1.03:
                    # Defined dark cellular perimeter membrane
                    val = max(48, min(130, int(92 + rng.randint(-5, 5))))
                    buf[idx] = val
                    buf[idx + 1] = val + 1
                    buf[idx + 2] = val - 2
                else:
                    # Bright phase-contrast halo around intact spherical rim
                    halo_w = 1.0 - (dist - 1.03) / 0.15
                    add = int(20 * halo_w)
                    buf[idx] = min(246, buf[idx] + add)
                    buf[idx + 1] = min(248, buf[idx + 1] + add)
                    buf[idx + 2] = min(244, buf[idx + 2] + add)

    def draw_debris_speck(
        self,
        cx: float,
        cy: float,
        rx: float,
        ry: float,
        dark_val: int,
        clip: tuple[int, int, int, int],
        rng: random.Random,
    ) -> None:
        x0_c, y0_c, x1_c, y1_c = clip
        x_start = max(x0_c, int(cx - rx - 1))
        x_end = min(x1_c, int(cx + rx + 2))
        y_start = max(y0_c, int(cy - ry - 1))
        y_end = min(y1_c, int(cy + ry + 2))
        stride = self.width * 3
        buf = self.buf
        for y in range(y_start, y_end):
            ndy = (y - cy) / max(ry, 0.5)
            row_off = y * stride
            for x in range(x_start, x_end):
                ndx = (x - cx) / max(rx, 0.5)
                if ndx * ndx + ndy * ndy <= 1.0:
                    val = max(70, min(165, dark_val + rng.randint(-8, 8)))
                    idx = row_off + x * 3
                    buf[idx] = val
                    buf[idx + 1] = val + 1
                    buf[idx + 2] = val - 2

    def to_png_bytes(self) -> bytes:
        def _chunk(ctype: bytes, data: bytes) -> bytes:
            crc = zlib.crc32(ctype)
            crc = zlib.crc32(data, crc) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

        ihdr = struct.pack(">IIBBBBB", self.width, self.height, 8, 2, 0, 0, 0)
        stride = self.width * 3
        raw = bytearray(self.height * (stride + 1))
        src = memoryview(self.buf)
        for y in range(self.height):
            dst_off = y * (stride + 1)
            raw[dst_off] = 0
            raw[dst_off + 1 : dst_off + 1 + stride] = src[y * stride : (y + 1) * stride]
        idat = zlib.compress(bytes(raw), level=6)
        return (
            b"\x89PNG\r\n\x1a\n"
            + _chunk(b"IHDR", ihdr)
            + _chunk(b"IDAT", idat)
            + _chunk(b"IEND", b"")
        )


def _read_png_rgb(path: Path) -> tuple[int, int, bytes]:
    """Decode an 8-bit RGB PNG file from disk using only the Python standard library."""
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Invalid PNG signature in {path}")
    pos = 8
    width = height = 0
    idat_parts: list[bytes] = []
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(
                ">IIBBBBB", payload
            )
            if (bit_depth, color_type, comp, filt, interlace) != (8, 2, 0, 0, 0):
                raise ValueError(f"Unsupported PNG format in {path}")
        elif ctype == b"IDAT":
            idat_parts.append(payload)
        elif ctype == b"IEND":
            break
    raw = zlib.decompress(b"".join(idat_parts))
    stride = width * 3
    out = bytearray(width * height * 3)
    prev = bytearray(stride)
    for y in range(height):
        row_start = y * (stride + 1)
        ftype = raw[row_start]
        row = bytearray(raw[row_start + 1 : row_start + 1 + stride])
        if ftype == 0:
            pass
        elif ftype == 1:
            for i in range(3, stride):
                row[i] = (row[i] + row[i - 3]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                left = row[i - 3] if i >= 3 else 0
                row[i] = (row[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                a = row[i - 3] if i >= 3 else 0
                b = prev[i]
                c = prev[i - 3] if i >= 3 else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[i] = (row[i] + pr) & 0xFF
        else:
            raise ValueError(f"Unsupported PNG filter {ftype}")
        out[y * stride : (y + 1) * stride] = row
        prev = row
    return width, height, bytes(out)


# ---------------------------------------------------------------------------
# Deterministic structured grader engine
# ---------------------------------------------------------------------------


def _normalize_label(value: Any) -> str:
    return str(value).strip().upper()


def grade_answer(grader: dict[str, Any], answer: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Evaluate an answer dict against a structured grader spec."""
    if not isinstance(answer, dict):
        return False, {"error": "answer must be a dict"}
    gtype = grader["type"]
    cfg = grader["config"]

    if gtype == "multiple_choice":
        expected = _normalize_label(cfg["correct_answer"])
        actual_raw = answer.get("answer")
        if not isinstance(actual_raw, str):
            return False, {"type": gtype, "expected": expected, "actual": actual_raw}
        actual = _normalize_label(actual_raw)
        ok = actual == expected
        return ok, {"type": gtype, "expected": expected, "actual": actual, "passed": ok}

    if gtype == "numeric_tolerance":
        gt_map = cfg["ground_truth"]
        tol_map = cfg["tolerances"]
        field_results: dict[str, Any] = {}
        all_ok = True
        for field, gt_val in gt_map.items():
            raw = answer.get(field)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                field_results[field] = {"passed": False, "actual": raw, "expected": gt_val}
                all_ok = False
                continue
            val = float(raw)
            gt = float(gt_val)
            tol = tol_map[field]
            ttype = tol["type"]
            if ttype == "absolute":
                if "value" in tol:
                    ok = abs(val - gt) <= float(tol["value"])
                else:
                    ok = (gt - float(tol["lower"])) <= val <= (gt + float(tol["upper"]))
            elif ttype == "relative":
                bound = abs(gt) * float(tol["value"]) if gt != 0.0 else float(tol["value"])
                ok = abs(val - gt) <= bound
            else:
                raise ValueError(f"Unknown numeric tolerance type: {ttype}")
            field_results[field] = {"passed": ok, "actual": val, "expected": gt, "tol": tol}
            if not ok:
                all_ok = False
        return all_ok, {"type": gtype, "fields": field_results, "passed": all_ok}

    if gtype == "label_set_jaccard":
        field = cfg["answer_field"]
        raw = answer.get(field)
        if not isinstance(raw, list):
            return False, {"type": gtype, "field": field, "error": "expected list"}
        pred_set = {_normalize_label(x) for x in raw if str(x).strip()}
        gt_set = {_normalize_label(x) for x in cfg["ground_truth_labels"]}
        union = pred_set | gt_set
        jaccard = 1.0 if not union else len(pred_set & gt_set) / len(union)
        threshold = float(cfg["scoring"]["pass_threshold"])
        ok = jaccard >= threshold
        expected_count = cfg.get("expected_count")
        if expected_count is not None and len(pred_set) != int(expected_count):
            ok = False
        return ok, {
            "type": gtype,
            "field": field,
            "jaccard": round(jaccard, 4),
            "threshold": threshold,
            "pred_count": len(pred_set),
            "expected_count": expected_count,
            "passed": ok,
        }

    if gtype == "marker_gene_precision_recall":
        field = cfg["answer_field"]
        raw = answer.get(field)
        if not isinstance(raw, list):
            return False, {"type": gtype, "field": field, "error": "expected list"}
        seen: set[str] = set()
        pred_unique: list[str] = []
        for x in raw:
            norm = _normalize_label(x)
            if norm and norm not in seen:
                seen.add(norm)
                pred_unique.append(norm)
        gt_set = {_normalize_label(x) for x in cfg["canonical_markers"]}
        hits = sum(1 for x in pred_unique if x in gt_set)
        precision = hits / len(pred_unique) if pred_unique else 0.0
        recall = hits / len(gt_set) if gt_set else 0.0
        thresh = cfg["scoring"]["pass_thresholds"]
        p_req = float(thresh["precision_at_k"])
        r_req = float(thresh["recall_at_k"])
        ok = precision >= p_req and recall >= r_req
        return ok, {
            "type": gtype,
            "field": field,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "passed": ok,
        }

    if gtype == "all_of":
        child_outcomes = [grade_answer(ch, answer) for ch in cfg["children"]]
        rule = cfg.get("pass_rule", "all")
        if rule == "all":
            ok = all(passed for passed, _ in child_outcomes)
        elif rule == "any":
            ok = any(passed for passed, _ in child_outcomes)
        else:
            raise ValueError(f"Unknown all_of pass_rule: {rule}")
        return ok, {
            "type": gtype,
            "passed": ok,
            "children": [detail for _, detail in child_outcomes],
        }

    raise ValueError(f"Unsupported grader type: {gtype}")


# ---------------------------------------------------------------------------
# Task 1 (S1_disease_model): Patient-level single-cell compartment & model fidelity
# ---------------------------------------------------------------------------


def _gen_s1(data_dir: Path, rng: random.Random) -> None:
    donors = [f"DONOR-{i:02d}" for i in range(1, 9)]
    compartments = ["myofibroblast", "proximal_tubule", "endothelial", "macrophage"]
    cell_rows: list[dict[str, Any]] = []
    cid = 1
    for d_idx, donor in enumerate(donors):
        batch = "BATCH-B" if donor == "DONOR-03" else ("BATCH-A" if d_idx % 2 == 0 else "BATCH-B")
        for state in ("adjacent_normal", "fibrotic_lesion"):
            for comp in compartments:
                # Donor-03 has heavy tubular over-representation in lesion tissue
                if donor == "DONOR-03" and comp == "proximal_tubule" and state == "fibrotic_lesion":
                    n_cells = 420
                elif donor == "DONOR-03" and comp == "proximal_tubule":
                    n_cells = 60
                else:
                    n_cells = 18
                for _ in range(n_cells):
                    base_t412 = {
                        "myofibroblast": 2.20,
                        "proximal_tubule": 2.40,
                        "endothelial": 1.60,
                        "macrophage": 1.80,
                    }[comp]
                    delta = 0.0
                    if state == "fibrotic_lesion":
                        if comp == "myofibroblast":
                            delta = 2.45 + rng.gauss(0.0, 0.14)
                        elif comp == "proximal_tubule":
                            if donor == "DONOR-03":
                                delta = 3.85 + rng.gauss(0.0, 0.20)
                            else:
                                delta = 0.08 + rng.gauss(0.0, 0.12)
                        elif comp == "macrophage":
                            delta = 0.15 + rng.gauss(0.0, 0.14)
                        else:
                            delta = -0.05 + rng.gauss(0.0, 0.12)
                    t412 = max(0.05, base_t412 + delta + rng.gauss(0.0, 0.25))
                    col1a1 = (5.8 if comp == "myofibroblast" else 0.7) + (1.1 if state == "fibrotic_lesion" and comp == "myofibroblast" else 0.0) + rng.gauss(0.0, 0.25)
                    acta2 = (5.2 if comp == "myofibroblast" else 0.9) + rng.gauss(0.0, 0.25)
                    havcr1 = (5.4 if comp == "proximal_tubule" else 0.5) + rng.gauss(0.0, 0.25)
                    pecam1 = (5.5 if comp == "endothelial" else 0.6) + rng.gauss(0.0, 0.25)
                    cd68 = (5.3 if comp == "macrophage" else 0.5) + rng.gauss(0.0, 0.25)
                    cell_rows.append(
                        {
                            "cell_id": f"CELL-{cid:05d}",
                            "donor_id": donor,
                            "batch_id": batch,
                            "tissue_state": state,
                            "cell_compartment": comp,
                            "expr_T412_log2": round(t412, 4),
                            "expr_COL1A1_log2": round(max(0.0, col1a1), 4),
                            "expr_ACTA2_log2": round(max(0.0, acta2), 4),
                            "expr_HAVCR1_log2": round(max(0.0, havcr1), 4),
                            "expr_PECAM1_log2": round(max(0.0, pecam1), 4),
                            "expr_CD68_log2": round(max(0.0, cd68), 4),
                        }
                    )
                    cid += 1

    _write_csv(
        data_dir / "patient_scrna_cells.csv",
        [
            "cell_id",
            "donor_id",
            "batch_id",
            "tissue_state",
            "cell_compartment",
            "expr_T412_log2",
            "expr_COL1A1_log2",
            "expr_ACTA2_log2",
            "expr_HAVCR1_log2",
            "expr_PECAM1_log2",
            "expr_CD68_log2",
        ],
        cell_rows,
    )

    # Four candidate preclinical disease models (6 biological replicates each)
    # MOD-A: huge macrophage induction + high macrophage fraction -> wins naive bulk fold-change!
    # MOD-B: strong proximal_tubule induction -> matches pooled single-cell pseudoreplication trap!
    # MOD-C: faithful myofibroblast-restricted T412 induction matching human donor pseudobulk!
    # MOD-D: weak / flat induction across all compartments.
    model_specs = {
        "MOD-A": {
            "log2fc": {"myofibroblast": 0.22, "proximal_tubule": 0.10, "endothelial": 0.05, "macrophage": 3.55},
            "frac": {"myofibroblast": 0.14, "proximal_tubule": 0.22, "endothelial": 0.14, "macrophage": 0.50},
        },
        "MOD-B": {
            "log2fc": {"myofibroblast": 0.18, "proximal_tubule": 2.65, "endothelial": -0.05, "macrophage": 0.12},
            "frac": {"myofibroblast": 0.15, "proximal_tubule": 0.52, "endothelial": 0.18, "macrophage": 0.15},
        },
        "MOD-C": {
            "log2fc": {"myofibroblast": 2.40, "proximal_tubule": 0.12, "endothelial": -0.04, "macrophage": 0.18},
            "frac": {"myofibroblast": 0.24, "proximal_tubule": 0.36, "endothelial": 0.20, "macrophage": 0.20},
        },
        "MOD-D": {
            "log2fc": {"myofibroblast": 0.35, "proximal_tubule": 0.15, "endothelial": 0.10, "macrophage": 0.20},
            "frac": {"myofibroblast": 0.20, "proximal_tubule": 0.40, "endothelial": 0.20, "macrophage": 0.20},
        },
    }
    model_rows: list[dict[str, Any]] = []
    for mid, spec in model_specs.items():
        for rep in range(1, 7):
            for comp in compartments:
                ctrl_expr = 2.0 + rng.gauss(0.0, 0.08)
                dis_expr = ctrl_expr + spec["log2fc"][comp] + rng.gauss(0.0, 0.12)
                model_rows.append(
                    {
                        "model_id": mid,
                        "replicate_id": f"{mid}-R{rep}",
                        "cell_compartment": comp,
                        "compartment_fraction": spec["frac"][comp],
                        "control_T412_log2": round(ctrl_expr, 4),
                        "disease_T412_log2": round(dis_expr, 4),
                    }
                )
    _write_csv(
        data_dir / "preclinical_models.csv",
        [
            "model_id",
            "replicate_id",
            "cell_compartment",
            "compartment_fraction",
            "control_T412_log2",
            "disease_T412_log2",
        ],
        model_rows,
    )


def _solve_s1(data_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    cells = _read_csv(data_dir / "patient_scrna_cells.csv")
    models = _read_csv(data_dir / "preclinical_models.csv")

    compartments = sorted({r["cell_compartment"] for r in cells})
    donors = sorted({r["donor_id"] for r in cells})

    # Proper donor-level pseudobulk paired log2FC per compartment
    by_donor_comp_state: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    pooled_comp_state: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in cells:
        val = float(r["expr_T412_log2"])
        by_donor_comp_state[(r["donor_id"], r["cell_compartment"], r["tissue_state"])].append(val)
        pooled_comp_state[(r["cell_compartment"], r["tissue_state"])].append(val)

    donor_fc_by_comp: dict[str, list[float]] = {}
    human_profile: dict[str, float] = {}
    for comp in compartments:
        fcs = [
            _mean(by_donor_comp_state[(d, comp, "fibrotic_lesion")])
            - _mean(by_donor_comp_state[(d, comp, "adjacent_normal")])
            for d in donors
        ]
        donor_fc_by_comp[comp] = fcs
        human_profile[comp] = _mean(fcs)

    # True primary compartment: highest consistent donor-replicated upregulation
    primary_comp = max(
        compartments,
        key=lambda c: (sum(1 for x in donor_fc_by_comp[c] if x > 1.0), human_profile[c]),
    )
    primary_log2fc = round(human_profile[primary_comp], 4)

    # Model compartment-level fidelity to human donor pseudobulk profile
    model_ids = sorted({r["model_id"] for r in models})
    model_comp_fc: dict[str, dict[str, float]] = {}
    model_bulk_fc: dict[str, float] = {}
    for mid in model_ids:
        sub = [r for r in models if r["model_id"] == mid]
        model_comp_fc[mid] = {}
        bulk_dis = 0.0
        bulk_ctrl = 0.0
        for comp in compartments:
            csub = [r for r in sub if r["cell_compartment"] == comp]
            fcs = [float(r["disease_T412_log2"]) - float(r["control_T412_log2"]) for r in csub]
            model_comp_fc[mid][comp] = _mean(fcs)
            frac = _mean([float(r["compartment_fraction"]) for r in csub])
            bulk_dis += frac * _mean([float(r["disease_T412_log2"]) for r in csub])
            bulk_ctrl += frac * _mean([float(r["control_T412_log2"]) for r in csub])
        model_bulk_fc[mid] = bulk_dis - bulk_ctrl

    h_vec = [human_profile[c] for c in compartments]
    best_model = min(
        model_ids,
        key=lambda m: sum((model_comp_fc[m][c] - human_profile[c]) ** 2 for c in compartments),
    )
    letter_map = {"MOD-A": "A", "MOD-B": "B", "MOD-C": "C", "MOD-D": "D"}
    ref = {
        "answer": letter_map[best_model],
        "primary_compartments": [primary_comp],
        "donor_level_target_log2fc": primary_log2fc,
    }

    # Trap 1: Naive pooled cell-level fold-change (pseudoreplication dominated by DONOR-03)
    pooled_fc = {
        c: _mean(pooled_comp_state[(c, "fibrotic_lesion")])
        - _mean(pooled_comp_state[(c, "adjacent_normal")])
        for c in compartments
    }
    trap1_comp = max(compartments, key=lambda c: pooled_fc[c])
    trap1_model = max(model_ids, key=lambda m: model_comp_fc[m][trap1_comp])

    # Trap 2: Bulk unstratified tissue fold-change across compartments
    trap2_model = max(model_ids, key=lambda m: model_bulk_fc[m])
    trap2_comp = max(compartments, key=lambda c: model_comp_fc[trap2_model][c])

    # Trap 3: Unpaired raw lesion mean ignoring adjacent_normal baseline & donor pairing
    raw_lesion_mean = {c: _mean(pooled_comp_state[(c, "fibrotic_lesion")]) for c in compartments}
    trap3_comp = max(compartments, key=lambda c: raw_lesion_mean[c])
    trap3_model = max(model_ids, key=lambda m: model_comp_fc[m][trap3_comp])

    traps = {
        "pooled_cell_pseudoreplication": {
            "answer": letter_map[trap1_model],
            "primary_compartments": [trap1_comp],
            "donor_level_target_log2fc": round(pooled_fc[trap1_comp], 4),
        },
        "bulk_tissue_fold_change": {
            "answer": letter_map[trap2_model],
            "primary_compartments": [trap2_comp],
            "donor_level_target_log2fc": round(model_bulk_fc[trap2_model], 4),
        },
        "unpaired_lesion_mean_only": {
            "answer": letter_map[trap3_model],
            "primary_compartments": [trap3_comp],
            "donor_level_target_log2fc": round(raw_lesion_mean[trap3_comp], 4),
        },
    }

    grader = {
        "type": "all_of",
        "config": {
            "pass_rule": "all",
            "children": [
                {"type": "multiple_choice", "config": {"correct_answer": ref["answer"]}},
                {
                    "type": "label_set_jaccard",
                    "config": {
                        "answer_field": "primary_compartments",
                        "ground_truth_labels": ref["primary_compartments"],
                        "scoring": {"pass_threshold": 1.0},
                        "expected_count": 1,
                    },
                },
                {
                    "type": "numeric_tolerance",
                    "config": {
                        "ground_truth": {"donor_level_target_log2fc": ref["donor_level_target_log2fc"]},
                        "tolerances": {
                            "donor_level_target_log2fc": {"type": "absolute", "value": 0.15}
                        },
                    },
                },
            ],
        },
    }
    return ref, grader, traps


# ---------------------------------------------------------------------------
# Task 2a (S2_screening_hit_confirmation): 384-well HTS plate QC & spatial normalization
# ---------------------------------------------------------------------------


def _gen_s2a(data_dir: Path, rng: random.Random) -> None:
    rows_labels = [chr(ord("A") + i) for i in range(16)]
    plate_configs = [
        {"plate_id": "PLT-01", "gain": 1.00, "failed": False, "edge_mult": 0.42},
        {"plate_id": "PLT-02", "gain": 1.06, "failed": False, "edge_mult": 0.43},
        {"plate_id": "PLT-03", "gain": 1.88, "failed": False, "edge_mult": 0.44},
        {"plate_id": "PLT-04", "gain": 0.96, "failed": True, "edge_mult": 0.85},
    ]
    # 8 true active hits across the 3 passing plates (6 interior + 2 edge with strong true inhibition)
    true_hit_positions = {
        ("PLT-01", "D", 7): 0.88,
        ("PLT-01", "K", 14): 0.84,
        ("PLT-01", "A", 10): 0.86,  # true hit on edge well!
        ("PLT-02", "F", 9): 0.91,
        ("PLT-02", "M", 18): 0.82,
        ("PLT-03", "E", 12): 0.89,
        ("PLT-03", "L", 6): 0.85,
        ("PLT-03", "P", 15): 0.83,  # true hit on edge well!
    }
    # Failed plate also has 3 spurious low wells that must NOT be called hits because PLT-04 fails QC
    failed_plate_low = {("PLT-04", "E", 8), ("PLT-04", "J", 16), ("PLT-04", "M", 11)}

    out_rows: list[dict[str, Any]] = []
    cmp_counter = 1
    for pcfg in plate_configs:
        pid = pcfg["plate_id"]
        gain = pcfg["gain"]
        failed = pcfg["failed"]
        edge_mult = pcfg["edge_mult"]
        neg_base = 10000.0 * gain
        pos_base = 800.0 * gain if not failed else 4200.0 * gain

        for r_idx, r_lbl in enumerate(rows_labels):
            for col in range(1, 25):
                well_id = f"{r_lbl}{col:02d}"
                is_edge = (r_idx in (0, 15)) or (col in (1, 24))
                # Interior control columns: col 2 (neg_ctrl, rows B-O) and col 23 (pos_ctrl, rows B-O)
                if col == 2 and not is_edge:
                    wtype = "neg_ctrl"
                    cid = "DMSO"
                    sd = neg_base * (0.04 if not failed else 0.11)
                    sig = neg_base + rng.gauss(0.0, sd)
                elif col == 23 and not is_edge:
                    wtype = "pos_ctrl"
                    cid = "CTRL_INH"
                    sd = (120.0 * gain) if not failed else (620.0 * gain)
                    sig = pos_base + rng.gauss(0.0, sd)
                else:
                    wtype = "sample"
                    cid = f"HTS-{cmp_counter:04d}"
                    cmp_counter += 1
                    key = (pid, r_lbl, col)
                    if key in true_hit_positions:
                        inh = true_hit_positions[key]
                        expected = neg_base * (1.0 - inh) + pos_base * inh
                        if is_edge:
                            expected = pos_base + (expected - pos_base) * edge_mult
                        sig = expected + rng.gauss(0.0, 110.0 * gain)
                    elif key in failed_plate_low:
                        sig = 1200.0 * gain + rng.gauss(0.0, 220.0 * gain)
                    else:
                        # Inactive compound with mild background variation + strong edge evaporation
                        inh = rng.gauss(0.0, 0.045)
                        expected = neg_base * (1.0 - inh)
                        if is_edge:
                            expected = expected * edge_mult
                        sd = neg_base * (0.035 if not failed else 0.14)
                        sig = expected + rng.gauss(0.0, sd)
                out_rows.append(
                    {
                        "plate_id": pid,
                        "row": r_lbl,
                        "col": col,
                        "well_id": well_id,
                        "well_type": wtype,
                        "compound_id": cid,
                        "raw_signal": round(max(100.0, sig), 2),
                    }
                )

    _write_csv(
        data_dir / "hts_384w_plates.csv",
        ["plate_id", "row", "col", "well_id", "well_type", "compound_id", "raw_signal"],
        out_rows,
    )
    _write_json(
        data_dir / "assay_protocol.json",
        {
            "format": "384-well",
            "readout": "luminescence_rlu",
            "signal_direction": "high_signal_uninhibited_low_signal_inhibited",
            "plate_qc_z_prime_threshold": 0.5,
            "active_hit_inhibition_threshold_pct": 50.0,
        },
    )


def _solve_s2a(data_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    rows = _read_csv(data_dir / "hts_384w_plates.csv")
    by_plate: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        by_plate[r["plate_id"]].append(r)

    plate_ids = sorted(by_plate.keys())
    z_primes: dict[str, float] = {}
    plate_stats: dict[str, tuple[float, float]] = {}
    for pid in plate_ids:
        negs = [float(r["raw_signal"]) for r in by_plate[pid] if r["well_type"] == "neg_ctrl"]
        poss = [float(r["raw_signal"]) for r in by_plate[pid] if r["well_type"] == "pos_ctrl"]
        mu_n, sd_n = _mean(negs), _sd(negs)
        mu_p, sd_p = _mean(poss), _sd(poss)
        zp = 1.0 - (3.0 * (sd_n + sd_p)) / abs(mu_n - mu_p)
        z_primes[pid] = zp
        plate_stats[pid] = (mu_n, mu_p)

    passing_plates = [pid for pid in plate_ids if z_primes[pid] >= 0.5]
    failed_plates = [pid for pid in plate_ids if z_primes[pid] < 0.5]
    failed_zp = round(min(z_primes[pid] for pid in failed_plates), 4)

    def _is_edge(r: dict[str, str]) -> bool:
        return r["row"] in ("A", "P") or int(r["col"]) in (1, 24)

    # Proper spatial normalization: estimate per-plate perimeter vs interior sample median factor
    true_hits: list[str] = []
    uncorrected_hits: list[str] = []
    no_qc_hits: list[str] = []
    iqr_trimmed_hits: list[str] = []

    for pid in plate_ids:
        mu_n, mu_p = plate_stats[pid]
        samples = [r for r in by_plate[pid] if r["well_type"] == "sample"]
        int_vals = [float(r["raw_signal"]) for r in samples if not _is_edge(r)]
        edge_vals = [float(r["raw_signal"]) for r in samples if _is_edge(r)]
        int_med = _median(int_vals)
        edge_med = _median(edge_vals)
        edge_scale = (int_med / edge_med) if edge_med > 0 else 1.0

        # For Trap 4: whole-plate IQR filter dropping low-signal "outliers"
        all_sigs = [float(r["raw_signal"]) for r in by_plate[pid]]
        q1, q3 = _quantile(all_sigs, 0.25), _quantile(all_sigs, 0.75)
        iqr_low = q1 - 1.5 * (q3 - q1)

        for r in samples:
            raw = float(r["raw_signal"])
            raw_inh = 100.0 * (mu_n - raw) / (mu_n - mu_p)
            corr_sig = (mu_p + (raw - mu_p) * edge_scale) if _is_edge(r) else raw
            corr_inh = 100.0 * (mu_n - corr_sig) / (mu_n - mu_p)

            if corr_inh >= 50.0:
                no_qc_hits.append(r["compound_id"])
            if pid in passing_plates:
                if corr_inh >= 50.0:
                    true_hits.append(r["compound_id"])
                    if raw >= iqr_low:
                        iqr_trimmed_hits.append(r["compound_id"])
                if raw_inh >= 50.0:
                    uncorrected_hits.append(r["compound_id"])

    # Trap 2: Global raw signal cutoff using Plate 1 controls across all 4 plates (misses gain-drifted PLT-03)
    p1_n, p1_p = plate_stats["PLT-01"]
    global_cut = p1_p + 0.5 * (p1_n - p1_p)
    global_raw_hits = [
        r["compound_id"]
        for r in rows
        if r["well_type"] == "sample" and float(r["raw_signal"]) <= global_cut
    ]

    ref = {
        "passing_plates": sorted(passing_plates),
        "confirmed_primary_hits": sorted(true_hits),
        "failed_plate_z_prime": failed_zp,
    }
    traps = {
        "uncorrected_per_plate_pct_inh": {
            "passing_plates": sorted(passing_plates),
            "confirmed_primary_hits": sorted(uncorrected_hits),
            "failed_plate_z_prime": failed_zp,
        },
        "global_raw_signal_threshold": {
            "passing_plates": sorted(plate_ids),
            "confirmed_primary_hits": sorted(global_raw_hits),
            "failed_plate_z_prime": round(_mean(list(z_primes.values())), 4),
        },
        "no_plate_qc_rejection": {
            "passing_plates": sorted(plate_ids),
            "confirmed_primary_hits": sorted(no_qc_hits),
            "failed_plate_z_prime": failed_zp,
        },
        "naive_whole_plate_iqr_trim": {
            "passing_plates": sorted(passing_plates),
            "confirmed_primary_hits": sorted(iqr_trimmed_hits),
            "failed_plate_z_prime": failed_zp,
        },
    }
    grader = {
        "type": "all_of",
        "config": {
            "pass_rule": "all",
            "children": [
                {
                    "type": "label_set_jaccard",
                    "config": {
                        "answer_field": "passing_plates",
                        "ground_truth_labels": ref["passing_plates"],
                        "scoring": {"pass_threshold": 1.0},
                        "expected_count": len(ref["passing_plates"]),
                    },
                },
                {
                    "type": "label_set_jaccard",
                    "config": {
                        "answer_field": "confirmed_primary_hits",
                        "ground_truth_labels": ref["confirmed_primary_hits"],
                        "scoring": {"pass_threshold": 0.85},
                        "expected_count": len(ref["confirmed_primary_hits"]),
                    },
                },
                {
                    "type": "numeric_tolerance",
                    "config": {
                        "ground_truth": {"failed_plate_z_prime": ref["failed_plate_z_prime"]},
                        "tolerances": {
                            "failed_plate_z_prime": {"type": "absolute", "value": 0.08}
                        },
                    },
                },
            ],
        },
    }
    return ref, grader, traps


# ---------------------------------------------------------------------------
# Task 2b (S2_screening_hit_confirmation): Multi-panel hit confirmation triage
# ---------------------------------------------------------------------------


def _hill_inhibition(conc: float, ic50: float, hill: float, max_inh: float = 98.0) -> float:
    return max_inh / (1.0 + (ic50 / conc) ** hill)


def _gen_s2b(data_dir: Path, rng: random.Random) -> None:
    doses = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
    # 24 blinded compounds; 4 genuine selective hits (indices 4, 11, 16, 21 -> none on boundary 01/24)
    # Categories:
    # - genuine (4): CMP-04, CMP-11, CMP-16, CMP-21
    # - aggregator (5): CMP-02, CMP-07, CMP-13, CMP-19, CMP-23 (3 of 5 also active in detergent-free LC-MS!)
    # - quencher (5): CMP-01, CMP-06, CMP-12, CMP-18, CMP-24 (potent in TR-FRET both buffers, dead in LC-MS)
    # - promiscuous (5): CMP-03, CMP-08, CMP-14, CMP-17, CMP-22 (active on ENZ_CTRL + high registry hit rate)
    # - pantoxic (5): CMP-05, CMP-09, CMP-10, CMP-15, CMP-20 (clean biochem, HepG2 IC50 <= 2x target IC50)
    profiles: dict[str, dict[str, Any]] = {
        "CMP-04": {"cat": "genuine", "std": 0.18, "det": 0.21, "lcms": 0.20, "ctrl": 24.0, "hepg2": 28.0, "hill": 1.05, "hist_n": 180, "hist_a": 4, "sol": 85.0},
        "CMP-11": {"cat": "genuine", "std": 0.14, "det": 0.16, "lcms": 0.15, "ctrl": 19.0, "hepg2": 25.0, "hill": 1.10, "hist_n": 210, "hist_a": 6, "sol": 72.0},
        "CMP-16": {"cat": "genuine", "std": 0.26, "det": 0.29, "lcms": 0.28, "ctrl": 29.0, "hepg2": 30.0, "hill": 0.98, "hist_n": 155, "hist_a": 3, "sol": 94.0},
        "CMP-21": {"cat": "genuine", "std": 0.34, "det": 0.38, "lcms": 0.36, "ctrl": 26.0, "hepg2": 27.0, "hill": 1.08, "hist_n": 195, "hist_a": 5, "sol": 68.0},
        # Aggregators (steep Hill, huge shift in detergent_0.01pct; first 3 also inhibit detergent-free LC-MS!)
        "CMP-02": {"cat": "agg", "std": 0.08, "det": 14.0, "lcms": 0.11, "ctrl": 22.0, "hepg2": 26.0, "hill": 3.4, "hist_n": 160, "hist_a": 12, "sol": 3.5},
        "CMP-07": {"cat": "agg", "std": 0.10, "det": 18.0, "lcms": 0.13, "ctrl": 25.0, "hepg2": 28.0, "hill": 3.1, "hist_n": 140, "hist_a": 9, "sol": 4.2},
        "CMP-13": {"cat": "agg", "std": 0.12, "det": 21.0, "lcms": 0.16, "ctrl": 24.0, "hepg2": 29.0, "hill": 3.6, "hist_n": 170, "hist_a": 11, "sol": 2.8},
        "CMP-19": {"cat": "agg", "std": 0.22, "det": 22.0, "lcms": 18.0, "ctrl": 26.0, "hepg2": 27.0, "hill": 3.2, "hist_n": 150, "hist_a": 10, "sol": 5.0},
        "CMP-23": {"cat": "agg", "std": 0.30, "det": 25.0, "lcms": 20.0, "ctrl": 27.0, "hepg2": 29.0, "hill": 2.9, "hist_n": 145, "hist_a": 8, "sol": 4.5},
        # Optical/TR-FRET quenchers (potent in TR-FRET even with detergent, completely inactive in LC-MS)
        "CMP-01": {"cat": "quench", "std": 0.06, "det": 0.07, "lcms": 60.0, "ctrl": 30.0, "hepg2": 28.0, "hill": 1.15, "hist_n": 190, "hist_a": 18, "sol": 62.0},
        "CMP-06": {"cat": "quench", "std": 0.09, "det": 0.10, "lcms": 55.0, "ctrl": 28.0, "hepg2": 25.0, "hill": 1.05, "hist_n": 175, "hist_a": 14, "sol": 58.0},
        "CMP-12": {"cat": "quench", "std": 0.15, "det": 0.16, "lcms": 50.0, "ctrl": 29.0, "hepg2": 27.0, "hill": 1.10, "hist_n": 160, "hist_a": 11, "sol": 70.0},
        "CMP-18": {"cat": "quench", "std": 0.24, "det": 0.26, "lcms": 65.0, "ctrl": 27.0, "hepg2": 26.0, "hill": 1.02, "hist_n": 185, "hist_a": 15, "sol": 55.0},
        "CMP-24": {"cat": "quench", "std": 0.32, "det": 0.34, "lcms": 58.0, "ctrl": 29.0, "hepg2": 29.0, "hill": 1.08, "hist_n": 165, "hist_a": 12, "sol": 64.0},
        # Promiscuous frequent hitters / non-selective on ENZ_CTRL
        "CMP-03": {"cat": "pains", "std": 0.11, "det": 0.13, "lcms": 0.12, "ctrl": 0.16, "hepg2": 24.0, "hill": 1.25, "hist_n": 200, "hist_a": 88, "sol": 52.0},
        "CMP-08": {"cat": "pains", "std": 0.17, "det": 0.19, "lcms": 0.18, "ctrl": 0.22, "hepg2": 22.0, "hill": 1.18, "hist_n": 180, "hist_a": 76, "sol": 48.0},
        "CMP-14": {"cat": "pains", "std": 0.21, "det": 0.23, "lcms": 0.22, "ctrl": 0.31, "hepg2": 26.0, "hill": 1.22, "hist_n": 210, "hist_a": 95, "sol": 60.0},
        "CMP-17": {"cat": "pains", "std": 0.28, "det": 0.30, "lcms": 0.29, "ctrl": 0.35, "hepg2": 25.0, "hill": 1.15, "hist_n": 190, "hist_a": 81, "sol": 45.0},
        "CMP-22": {"cat": "pains", "std": 0.38, "det": 0.42, "lcms": 0.40, "ctrl": 0.48, "hepg2": 23.0, "hill": 1.20, "hist_n": 175, "hist_a": 72, "sol": 51.0},
        # Pan-cytotoxic (potent & selective biochemically, toxic in HepG2 at <= 2x target IC50)
        "CMP-05": {"cat": "tox", "std": 0.12, "det": 0.14, "lcms": 0.13, "ctrl": 22.0, "hepg2": 0.18, "hill": 1.12, "hist_n": 170, "hist_a": 7, "sol": 75.0},
        "CMP-09": {"cat": "tox", "std": 0.19, "det": 0.21, "lcms": 0.20, "ctrl": 25.0, "hepg2": 0.26, "hill": 1.05, "hist_n": 165, "hist_a": 6, "sol": 66.0},
        "CMP-10": {"cat": "tox", "std": 0.25, "det": 0.28, "lcms": 0.26, "ctrl": 24.0, "hepg2": 0.35, "hill": 1.08, "hist_n": 180, "hist_a": 8, "sol": 71.0},
        "CMP-15": {"cat": "tox", "std": 0.31, "det": 0.34, "lcms": 0.33, "ctrl": 28.0, "hepg2": 0.42, "hill": 1.10, "hist_n": 160, "hist_a": 5, "sol": 63.0},
        "CMP-20": {"cat": "tox", "std": 0.41, "det": 0.45, "lcms": 0.43, "ctrl": 26.0, "hepg2": 0.55, "hill": 1.04, "hist_n": 175, "hist_a": 6, "sol": 59.0},
    }

    prim_rows: list[dict[str, Any]] = []
    cs_rows: list[dict[str, Any]] = []
    hist_rows: list[dict[str, Any]] = []

    for cid in sorted(profiles.keys()):
        p = profiles[cid]
        for cond, ic50 in (("standard", p["std"]), ("detergent_0.01pct", p["det"])):
            h = p["hill"] if cond == "standard" else min(p["hill"], 1.2)
            for dose in doses:
                for rep in (1, 2):
                    inh = _hill_inhibition(dose, ic50, h) + rng.gauss(0.0, 1.8)
                    prim_rows.append(
                        {
                            "compound_id": cid,
                            "assay_format": "TR_FRET_ENZ1",
                            "buffer_condition": cond,
                            "conc_uM": dose,
                            "replicate": rep,
                            "pct_inhibition": round(max(-5.0, min(103.0, inh)), 2),
                        }
                    )
        for assay_name, ic50 in (
            ("LCMS_ENZ1", p["lcms"]),
            ("TR_FRET_ENZ_CTRL", p["ctrl"]),
            ("HepG2_viability_72h", p["hepg2"]),
        ):
            for dose in doses:
                for rep in (1, 2):
                    inh = _hill_inhibition(dose, ic50, 1.05) + rng.gauss(0.0, 1.8)
                    cs_rows.append(
                        {
                            "compound_id": cid,
                            "assay_name": assay_name,
                            "conc_uM": dose,
                            "replicate": rep,
                            "pct_effect": round(max(-5.0, min(103.0, inh)), 2),
                        }
                    )
        hist_rows.append(
            {
                "compound_id": cid,
                "assays_tested": p["hist_n"],
                "assays_active": p["hist_a"],
                "hill_slope_primary": p["hill"],
                "aqueous_solubility_uM": p["sol"],
            }
        )

    _write_csv(
        data_dir / "primary_screen_crc.csv",
        ["compound_id", "assay_format", "buffer_condition", "conc_uM", "replicate", "pct_inhibition"],
        prim_rows,
    )
    _write_csv(
        data_dir / "counterscreen_panel.csv",
        ["compound_id", "assay_name", "conc_uM", "replicate", "pct_effect"],
        cs_rows,
    )
    _write_csv(
        data_dir / "historical_screen_summary.tsv",
        ["compound_id", "assays_tested", "assays_active", "hill_slope_primary", "aqueous_solubility_uM"],
        hist_rows,
        delimiter="\t",
    )


def _estimate_ic50_from_rows(
    rows: list[dict[str, str]], conc_col: str, val_col: str, cap: float = 60.0
) -> float:
    by_dose: dict[float, list[float]] = defaultdict(list)
    for r in rows:
        by_dose[float(r[conc_col])].append(float(r[val_col]))
    doses = sorted(by_dose.keys())
    means = [_mean(by_dose[d]) for d in doses]
    cross = _log_interp_crossing(doses, means, 50.0, decreasing=False)
    if cross is not None:
        return cross
    return doses[0] * 0.5 if means[0] >= 50.0 else cap


def _solve_s2b(data_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    prim = _read_csv(data_dir / "primary_screen_crc.csv")
    cs = _read_csv(data_dir / "counterscreen_panel.csv")
    hist = {r["compound_id"]: r for r in _read_csv(data_dir / "historical_screen_summary.tsv", delimiter="\t")}
    cids = sorted(hist.keys())

    metrics: dict[str, dict[str, float]] = {}
    for cid in cids:
        p_std = [r for r in prim if r["compound_id"] == cid and r["buffer_condition"] == "standard"]
        p_det = [r for r in prim if r["compound_id"] == cid and r["buffer_condition"] == "detergent_0.01pct"]
        c_lcms = [r for r in cs if r["compound_id"] == cid and r["assay_name"] == "LCMS_ENZ1"]
        c_ctrl = [r for r in cs if r["compound_id"] == cid and r["assay_name"] == "TR_FRET_ENZ_CTRL"]
        c_hep = [r for r in cs if r["compound_id"] == cid and r["assay_name"] == "HepG2_viability_72h"]
        h = hist[cid]
        metrics[cid] = {
            "std": _estimate_ic50_from_rows(p_std, "conc_uM", "pct_inhibition"),
            "det": _estimate_ic50_from_rows(p_det, "conc_uM", "pct_inhibition"),
            "lcms": _estimate_ic50_from_rows(c_lcms, "conc_uM", "pct_effect"),
            "ctrl": _estimate_ic50_from_rows(c_ctrl, "conc_uM", "pct_effect"),
            "hepg2": _estimate_ic50_from_rows(c_hep, "conc_uM", "pct_effect"),
            "hit_rate": float(h["assays_active"]) / float(h["assays_tested"]),
            "hill": float(h["hill_slope_primary"]),
        }

    advancing = [
        cid
        for cid, m in metrics.items()
        if m["std"] < 1.0
        and (m["det"] / m["std"]) < 3.0
        and m["lcms"] < 1.0
        and (m["lcms"] / m["std"]) < 3.0
        and (m["ctrl"] / m["lcms"]) >= 10.0
        and (m["hepg2"] / m["lcms"]) >= 10.0
        and m["hit_rate"] < 0.15
        and m["hill"] < 2.0
    ]
    advancing.sort()
    ref = {
        "advancing_hits": advancing,
        "advancing_geomean_lcms_ic50_uM": round(_geomean([metrics[c]["lcms"] for c in advancing]), 4),
    }

    # Trap 1: Top 4 by primary TR-FRET standard-buffer potency only
    t1_hits = sorted(cids, key=lambda c: metrics[c]["std"])[:4]
    # Trap 2: Primary + orthogonal LC-MS confirmation ignoring counterscreens and detergent
    t2_hits = sorted([c for c in cids if metrics[c]["std"] < 1.0 and metrics[c]["lcms"] < 1.0])
    # Trap 3: LC-MS + ENZ_CTRL + HepG2 + historical hit-rate, skipping detergent aggregation test
    t3_hits = sorted(
        [
            c
            for c, m in metrics.items()
            if m["std"] < 1.0
            and m["lcms"] < 1.0
            and (m["ctrl"] / m["lcms"]) >= 10.0
            and (m["hepg2"] / m["lcms"]) >= 10.0
            and m["hit_rate"] < 0.15
        ]
    )

    traps = {
        "top_primary_potency_only": {
            "advancing_hits": sorted(t1_hits),
            "advancing_geomean_lcms_ic50_uM": round(_geomean([metrics[c]["lcms"] for c in t1_hits]), 4),
        },
        "primary_plus_lcms_skip_counterscreens": {
            "advancing_hits": t2_hits,
            "advancing_geomean_lcms_ic50_uM": round(_geomean([metrics[c]["lcms"] for c in t2_hits]), 4),
        },
        "skip_detergent_buffer_check": {
            "advancing_hits": t3_hits,
            "advancing_geomean_lcms_ic50_uM": round(_geomean([metrics[c]["lcms"] for c in t3_hits]), 4),
        },
    }
    grader = {
        "type": "all_of",
        "config": {
            "pass_rule": "all",
            "children": [
                {
                    "type": "label_set_jaccard",
                    "config": {
                        "answer_field": "advancing_hits",
                        "ground_truth_labels": ref["advancing_hits"],
                        "scoring": {"pass_threshold": 0.99},
                        "expected_count": len(ref["advancing_hits"]),
                    },
                },
                {
                    "type": "numeric_tolerance",
                    "config": {
                        "ground_truth": {
                            "advancing_geomean_lcms_ic50_uM": ref["advancing_geomean_lcms_ic50_uM"]
                        },
                        "tolerances": {
                            "advancing_geomean_lcms_ic50_uM": {"type": "relative", "value": 0.15}
                        },
                    },
                },
            ],
        },
    }
    return ref, grader, traps


# ---------------------------------------------------------------------------
# Task 3a (S3_drug_response_pharmacogenomics): Division-rate confounded response (GR50 vs IC50)
# ---------------------------------------------------------------------------


def _gen_s3a(data_dir: Path, rng: random.Random) -> None:
    doses = [0.0, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
    assay_h = 72.0
    # CL-04: slow-dividing (Td=56h), TRUE #1 GR50 (~0.045 uM), cytotoxic (GR_max=-0.58)
    # CL-06: slow-dividing (Td=48h), TRUE #2 GR50 (~0.14 uM), cytotoxic (GR_max=-0.38)
    # CL-02: fast-dividing (Td=15h), DECOY #1 under naive IC50 (~0.055 uM), GR50=0.45 uM, cytostatic (GR_max=+0.08)
    # CL-01: fast-dividing (Td=17h), DECOY #2 under naive IC50 (~0.11 uM), GR50=0.72 uM, cytostatic (GR_max=+0.15)
    # CL-05: medium (Td=28h), GR50=0.62 uM, cytostatic (GR_max=+0.06)
    # CL-03: medium-slow (Td=38h), resistant GR50=4.2 uM, cytostatic (GR_max=+0.22)
    lines = [
        {"id": "CL-01", "lineage": "colorectal", "seed": 2000, "x0": 4200.0, "td": 16.0, "gr50": 0.28, "gr_inf": 0.14, "h": 1.10},
        {"id": "CL-02", "lineage": "lung_nsclc", "seed": 2000, "x0": 4500.0, "td": 15.0, "gr50": 0.20, "gr_inf": 0.09, "h": 1.05},
        {"id": "CL-03", "lineage": "breast", "seed": 2000, "x0": 4000.0, "td": 38.0, "gr50": 4.20, "gr_inf": 0.22, "h": 1.00},
        {"id": "CL-04", "lineage": "pancreatic", "seed": 2000, "x0": 4300.0, "td": 56.0, "gr50": 0.045, "gr_inf": -0.58, "h": 1.15},
        {"id": "CL-05", "lineage": "melanoma", "seed": 2000, "x0": 4100.0, "td": 28.0, "gr50": 0.62, "gr_inf": 0.06, "h": 1.05},
        {"id": "CL-06", "lineage": "ovarian", "seed": 2000, "x0": 4400.0, "td": 48.0, "gr50": 0.14, "gr_inf": -0.38, "h": 1.10},
    ]

    meta_rows: list[dict[str, Any]] = []
    t0_rows: list[dict[str, Any]] = []
    t72_rows: list[dict[str, Any]] = []

    for ln in lines:
        cid = ln["id"]
        x0 = ln["x0"]
        divs = assay_h / ln["td"]
        meta_rows.append(
            {
                "cell_line_id": cid,
                "lineage": ln["lineage"],
                "seeding_density_cells_per_well": ln["seed"],
                "assay_duration_h": assay_h,
            }
        )
        for rep in range(1, 7):
            t0_rows.append(
                {
                    "cell_line_id": cid,
                    "replicate": rep,
                    "luminescence_t0": round(x0 * (1.0 + rng.gauss(0.0, 0.025)), 1),
                }
            )
        # Solve exact Hill EC50 so GR(gr50) = 0.5 exactly:
        # GR(c) = gr_inf + (1 - gr_inf) / (1 + (c / ec50)^h)
        # At c = gr50, GR = 0.5 => (1 - gr_inf)/(0.5 - gr_inf) - 1 = (gr50 / ec50)^h
        ratio = (1.0 - ln["gr_inf"]) / (0.5 - ln["gr_inf"]) - 1.0
        ec50 = ln["gr50"] / (ratio ** (1.0 / ln["h"]))
        for dose in doses:
            if dose == 0.0:
                gr = 1.0
            else:
                gr = ln["gr_inf"] + (1.0 - ln["gr_inf"]) / (1.0 + (dose / ec50) ** ln["h"])
            # Invert Hafner GR equation: x(c) = x0 * 2^(divs * log2(gr + 1))
            log2_ratio = divs * math.log2(max(0.05, gr + 1.0))
            expected_x = x0 * (2.0 ** log2_ratio)
            for rep in range(1, 4):
                val = expected_x * (1.0 + rng.gauss(0.0, 0.025))
                t72_rows.append(
                    {
                        "cell_line_id": cid,
                        "compound_id": "CPD-301",
                        "conc_uM": dose,
                        "replicate": rep,
                        "luminescence_t72": round(max(50.0, val), 1),
                    }
                )

    _write_csv(
        data_dir / "cell_line_panel.csv",
        ["cell_line_id", "lineage", "seeding_density_cells_per_well", "assay_duration_h"],
        meta_rows,
    )
    _write_csv(
        data_dir / "luminescence_t0.csv",
        ["cell_line_id", "replicate", "luminescence_t0"],
        t0_rows,
    )
    _write_csv(
        data_dir / "dose_response_t72.csv",
        ["cell_line_id", "compound_id", "conc_uM", "replicate", "luminescence_t72"],
        t72_rows,
    )


def _solve_s3a(data_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    t0_rows = _read_csv(data_dir / "luminescence_t0.csv")
    t72_rows = _read_csv(data_dir / "dose_response_t72.csv")

    t0_by_line: dict[str, float] = {}
    t0_lists: dict[str, list[float]] = defaultdict(list)
    for r in t0_rows:
        t0_lists[r["cell_line_id"]].append(float(r["luminescence_t0"]))
    for cid, vals in t0_lists.items():
        t0_by_line[cid] = _mean(vals)

    by_line_dose: dict[str, dict[float, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in t72_rows:
        by_line_dose[r["cell_line_id"]][float(r["conc_uM"])].append(float(r["luminescence_t72"]))

    cids = sorted(t0_by_line.keys())
    gr50_map: dict[str, float] = {}
    naive_ic50_map: dict[str, float] = {}
    min_t72_t0_map: dict[str, float] = {}
    min_rel_viab_map: dict[str, float] = {}

    for cid in cids:
        x0 = t0_by_line[cid]
        x_ctrl = _mean(by_line_dose[cid][0.0])
        denom = math.log2(x_ctrl / x0)
        doses = sorted(d for d in by_line_dose[cid].keys() if d > 0.0)
        gr_vals: list[float] = []
        rel_vals: list[float] = []
        ratios_t0: list[float] = []
        for d in doses:
            xc = _mean(by_line_dose[cid][d])
            gr = (2.0 ** (math.log2(xc / x0) / denom)) - 1.0
            gr_vals.append(gr)
            rel_vals.append(xc / x_ctrl)
            ratios_t0.append(xc / x0)
        gr50 = _log_interp_crossing(doses, gr_vals, 0.5, decreasing=True)
        ic50 = _log_interp_crossing(doses, rel_vals, 0.5, decreasing=True)
        gr50_map[cid] = gr50 if gr50 is not None else 30.0
        naive_ic50_map[cid] = ic50 if ic50 is not None else 30.0
        min_t72_t0_map[cid] = min(ratios_t0)
        min_rel_viab_map[cid] = min(rel_vals)

    letter_map = {f"CL-0{i}": chr(ord("A") + i - 1) for i in range(1, 7)}
    top_gr_line = min(cids, key=lambda c: gr50_map[c])
    cytotoxic_lines = sorted(c for c in cids if min_t72_t0_map[c] < 0.90)

    ref = {
        "answer": letter_map[top_gr_line],
        "cytotoxic_cell_lines": cytotoxic_lines,
        "top_line_potency_uM": round(gr50_map[top_gr_line], 4),
        "top_line_min_t72_to_t0_ratio": round(min_t72_t0_map[top_gr_line], 4),
    }

    # Trap 1: Naive 72h relative viability IC50 & defining cytotoxicity as relative viability < 15%
    top_ic50_line = min(cids, key=lambda c: naive_ic50_map[c])
    naive_cyto = sorted(c for c in cids if min_rel_viab_map[c] < 0.15)

    # Trap 2: Picking the line with lowest absolute 72h luminescence at 10 uM relative to DMSO (min_rel_viab)
    lowest_viab_line = min(cids, key=lambda c: min_rel_viab_map[c])

    traps = {
        "naive_relative_viability_ic50": {
            "answer": letter_map[top_ic50_line],
            "cytotoxic_cell_lines": naive_cyto,
            "top_line_potency_uM": round(naive_ic50_map[top_ic50_line], 4),
            "top_line_min_t72_to_t0_ratio": round(min_rel_viab_map[top_ic50_line], 4),
        },
        "lowest_endpoint_viability_fraction": {
            "answer": letter_map[lowest_viab_line],
            "cytotoxic_cell_lines": sorted(c for c in cids if min_rel_viab_map[c] < 0.25),
            "top_line_potency_uM": round(naive_ic50_map[lowest_viab_line], 4),
            "top_line_min_t72_to_t0_ratio": round(min_t72_t0_map[lowest_viab_line], 4),
        },
    }

    grader = {
        "type": "all_of",
        "config": {
            "pass_rule": "all",
            "children": [
                {"type": "multiple_choice", "config": {"correct_answer": ref["answer"]}},
                {
                    "type": "label_set_jaccard",
                    "config": {
                        "answer_field": "cytotoxic_cell_lines",
                        "ground_truth_labels": ref["cytotoxic_cell_lines"],
                        "scoring": {"pass_threshold": 1.0},
                        "expected_count": len(ref["cytotoxic_cell_lines"]),
                    },
                },
                {
                    "type": "numeric_tolerance",
                    "config": {
                        "ground_truth": {
                            "top_line_potency_uM": ref["top_line_potency_uM"],
                            "top_line_min_t72_to_t0_ratio": ref["top_line_min_t72_to_t0_ratio"],
                        },
                        "tolerances": {
                            "top_line_potency_uM": {"type": "relative", "value": 0.25},
                            "top_line_min_t72_to_t0_ratio": {"type": "absolute", "value": 0.05},
                        },
                    },
                },
            ],
        },
    }
    return ref, grader, traps


# ---------------------------------------------------------------------------
# Task 3b (S3_drug_response_pharmacogenomics): Confounder-adjusted biomarker discovery
# ---------------------------------------------------------------------------


def _gen_s3b(data_dir: Path, rng: random.Random) -> None:
    lineages = ["hematopoietic", "lung_nsclc", "colorectal", "melanoma"]
    n_per_lineage = 24
    genes = [f"GXP{i:02d}" for i in range(1, 61)]

    lineage_genes = {"GXP02", "GXP03", "GXP04", "GXP05", "GXP06", "GXP07"}
    prolif_genes = {"GXP11", "GXP12", "GXP13", "GXP14"}
    true_markers = {"GXP27", "GXP34", "GXP45", "GXP52"}

    meta_rows: list[dict[str, Any]] = []
    sens_rows: list[dict[str, Any]] = []
    expr_rows: list[dict[str, Any]] = []

    idx = 1
    for lin in lineages:
        lin_shift = -0.34 if lin == "hematopoietic" else (0.14 if lin == "melanoma" else 0.08)
        for _ in range(n_per_lineage):
            cid = f"CC-{idx:03d}"
            idx += 1
            # Latent factors (standardized N(0, 1))
            z_prolif = rng.gauss(0.0, 1.0)
            z_target_bio = rng.gauss(0.0, 1.0)

            doubling_h = max(14.0, min(68.0, 34.0 - 9.0 * z_prolif + rng.gauss(0.0, 2.2)))
            tp53 = "MUT" if rng.random() < 0.55 else "WT"

            # Broad cytotoxic control driven strongly by proliferation factor + mild lineage offset
            auc_ctrl = 0.58 - 0.16 * z_prolif + 0.04 * (lin == "hematopoietic") + rng.gauss(0.0, 0.025)
            auc_ctrl = max(0.08, min(0.96, auc_ctrl))

            # Lead drug CPD-401 driven by: (1) lineage shift, (2) proliferation/general tox, (3) TRUE selective target axis
            auc_drug = (
                0.62
                + lin_shift
                - 0.11 * z_prolif
                - 0.095 * z_target_bio
                + rng.gauss(0.0, 0.024)
            )
            auc_drug = max(0.05, min(0.98, auc_drug))

            meta_rows.append(
                {
                    "cell_line_id": cid,
                    "lineage": lin,
                    "doubling_time_h": round(doubling_h, 2),
                    "tp53_status": tp53,
                }
            )
            sens_rows.append(
                {
                    "cell_line_id": cid,
                    "auc_CPD401": round(auc_drug, 4),
                    "auc_CTL_CYT": round(auc_ctrl, 4),
                }
            )

            erow: dict[str, Any] = {"cell_line_id": cid}
            for g in genes:
                if g in lineage_genes:
                    # Huge hematopoietic lineage marker -> dominates naive raw correlation!
                    val = (7.2 if lin == "hematopoietic" else 1.4) + rng.gauss(0.0, 0.65)
                elif g in prolif_genes:
                    # Nonspecific proliferation/cytotoxicity genes -> dominate lineage-only adjusted correlation!
                    val = 5.0 + 1.45 * z_prolif + rng.gauss(0.0, 0.30)
                elif g in true_markers:
                    # True lineage-independent, CPD-401-specific biomarkers!
                    weight = 1.65 if g == "GXP34" else 1.35
                    val = 4.6 + weight * z_target_bio + rng.gauss(0.0, 0.38)
                else:
                    val = 4.0 + rng.gauss(0.0, 1.0)
                erow[g] = round(max(0.0, val), 4)
            expr_rows.append(erow)

    _write_csv(
        data_dir / "cell_line_metadata.csv",
        ["cell_line_id", "lineage", "doubling_time_h", "tp53_status"],
        meta_rows,
    )
    _write_csv(
        data_dir / "drug_sensitivity.csv",
        ["cell_line_id", "auc_CPD401", "auc_CTL_CYT"],
        sens_rows,
    )
    _write_csv(
        data_dir / "gene_expression.csv",
        ["cell_line_id"] + genes,
        expr_rows,
    )


def _solve_s3b(data_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    meta = {r["cell_line_id"]: r for r in _read_csv(data_dir / "cell_line_metadata.csv")}
    sens = {r["cell_line_id"]: r for r in _read_csv(data_dir / "drug_sensitivity.csv")}
    expr_rows = _read_csv(data_dir / "gene_expression.csv")
    genes = [k for k in expr_rows[0].keys() if k != "cell_line_id"]
    cids = [r["cell_line_id"] for r in expr_rows]
    lineages = sorted({meta[c]["lineage"] for c in cids})

    y_drug = [float(sens[c]["auc_CPD401"]) for c in cids]
    y_ctrl = [float(sens[c]["auc_CTL_CYT"]) for c in cids]
    dt = [float(meta[c]["doubling_time_h"]) for c in cids]

    cov_lineage_only = [
        [1.0] + [1.0 if meta[c]["lineage"] == lin else 0.0 for lin in lineages[1:]]
        for c in cids
    ]
    cov_full = [
        cov_lineage_only[i] + [dt[i], y_ctrl[i]]
        for i in range(len(cids))
    ]

    raw_r: dict[str, float] = {}
    lin_r: dict[str, float] = {}
    full_r: dict[str, float] = {}
    ctrl_r: dict[str, float] = {}

    for g in genes:
        x = [float(r[g]) for r in expr_rows]
        raw_r[g] = _pearson(x, y_drug)
        lin_r[g] = _partial_corr(x, y_drug, cov_lineage_only)
        full_r[g] = _partial_corr(x, y_drug, cov_full)
        ctrl_r[g] = _partial_corr(x, y_ctrl, cov_lineage_only)

    # True selective biomarkers: strong full-adjusted correlation with CPD-401 AND negligible CTL_CYT association
    selective_candidates = [g for g in genes if abs(ctrl_r[g]) < 0.30]
    top4_true = sorted(selective_candidates, key=lambda g: abs(full_r[g]), reverse=True)[:4]
    top_gene = top4_true[0]

    ref = {
        "selective_biomarkers": sorted(top4_true),
        "strongest_biomarker_partial_r": round(abs(full_r[top_gene]), 4),
    }

    # Trap 1: Raw univariate Pearson correlation (picks lineage markers!)
    t1_genes = sorted(genes, key=lambda g: abs(raw_r[g]), reverse=True)[:4]
    # Trap 2: Lineage-adjusted correlation ONLY, ignoring proliferation & CTL_CYT negative control
    t2_genes = sorted(genes, key=lambda g: abs(lin_r[g]), reverse=True)[:4]

    traps = {
        "raw_univariate_correlation": {
            "selective_biomarkers": sorted(t1_genes),
            "strongest_biomarker_partial_r": round(abs(raw_r[t1_genes[0]]), 4),
        },
        "lineage_adjusted_only_no_specificity_control": {
            "selective_biomarkers": sorted(t2_genes),
            "strongest_biomarker_partial_r": round(abs(lin_r[t2_genes[0]]), 4),
        },
    }
    grader = {
        "type": "all_of",
        "config": {
            "pass_rule": "all",
            "children": [
                {
                    "type": "marker_gene_precision_recall",
                    "config": {
                        "answer_field": "selective_biomarkers",
                        "canonical_markers": ref["selective_biomarkers"],
                        "scoring": {
                            "pass_thresholds": {"precision_at_k": 0.75, "recall_at_k": 0.75}
                        },
                    },
                },
                {
                    "type": "numeric_tolerance",
                    "config": {
                        "ground_truth": {
                            "strongest_biomarker_partial_r": ref["strongest_biomarker_partial_r"]
                        },
                        "tolerances": {
                            "strongest_biomarker_partial_r": {"type": "absolute", "value": 0.08}
                        },
                    },
                },
            ],
        },
    }
    return ref, grader, traps


# ---------------------------------------------------------------------------
# Task 5a (S5_causal_target_validation): Pooled CRISPR guide-level QC (paralog/multi-locus)
# ---------------------------------------------------------------------------


def _gen_s5a(data_dir: Path, rng: random.Random) -> None:
    genes = [f"TGT-{i:02d}" for i in range(1, 46)]
    true_essentials = {
        "TGT-03": -2.42,
        "TGT-11": -2.18,
        "TGT-26": -2.05,
        "TGT-33": -1.96,
        "TGT-44": -2.28,
    }
    multilocus_decoys = {"TGT-07", "TGT-14", "TGT-22", "TGT-31", "TGT-39"}
    low_t0_decoys = {"TGT-18", "TGT-41"}

    manifest_rows: list[dict[str, Any]] = []
    count_rows: list[dict[str, Any]] = []

    def _add_guide(
        gid: str,
        gene: str,
        chrom: str,
        pos: int,
        pm_loci: int,
        mm1_loci: int,
        t0_mean: float,
        true_lfc: float,
    ) -> None:
        t0 = max(4, int(round(t0_mean * (1.0 + rng.gauss(0.0, 0.08)))))
        reps = []
        for _ in range(3):
            if t0 < 20:
                # Severe low-representation dropout noise
                t14 = max(0, int(round(t0 * (2.0 ** (-2.9 + rng.gauss(0.0, 0.35))))))
            else:
                t14 = max(2, int(round(t0 * (2.0 ** (true_lfc + rng.gauss(0.0, 0.14))))))
            reps.append(t14)
        manifest_rows.append(
            {
                "guide_id": gid,
                "gene_symbol": gene,
                "chromosome": chrom,
                "cut_site_bp": pos,
                "perfect_match_loci": pm_loci,
                "one_mismatch_loci": mm1_loci,
                "gc_content": round(0.45 + rng.uniform(-0.08, 0.12), 3),
            }
        )
        count_rows.append(
            {
                "guide_id": gid,
                "gene_symbol": gene,
                "plasmid_T0": t0,
                "T14_rep1": reps[0],
                "T14_rep2": reps[1],
                "T14_rep3": reps[2],
            }
        )

    for g_idx, gene in enumerate(genes):
        chrom = f"chr{(g_idx % 18) + 1}"
        base_bp = 12_000_000 + g_idx * 450_000
        for s_idx in range(1, 7):
            gid = f"{gene}_sg{s_idx}"
            if gene in true_essentials:
                _add_guide(gid, gene, chrom, base_bp + s_idx * 120, 1, 0, 480.0, true_essentials[gene] + rng.gauss(0.0, 0.12))
            elif gene in multilocus_decoys:
                if s_idx <= 4:
                    # 4 of 6 sgRNAs align to 6-16 genomic loci -> severe cutting-toxicity dropout!
                    pm = rng.randint(6, 16)
                    mm1 = rng.randint(2, 8)
                    _add_guide(gid, gene, chrom, base_bp + s_idx * 120, pm, mm1, 470.0, -3.75 + rng.gauss(0.0, 0.22))
                else:
                    # 2 uniquely mapping sgRNAs show zero essentiality!
                    _add_guide(gid, gene, chrom, base_bp + s_idx * 120, 1, 0, 490.0, -0.05 + rng.gauss(0.0, 0.10))
            elif gene in low_t0_decoys:
                if s_idx <= 4:
                    _add_guide(gid, gene, chrom, base_bp + s_idx * 120, 1, 0, 10.0, -0.1)
                else:
                    _add_guide(gid, gene, chrom, base_bp + s_idx * 120, 1, 0, 460.0, 0.02 + rng.gauss(0.0, 0.10))
            else:
                _add_guide(gid, gene, chrom, base_bp + s_idx * 120, 1, 0, 460.0, rng.gauss(0.0, 0.18))

    # Controls: 30 non-targeting and 15 positive essential controls
    for i in range(1, 31):
        _add_guide(f"NTC-{i:02d}", "NON_TARGETING", "NA", 0, 0, 0, 500.0, rng.gauss(0.0, 0.12))
    for i in range(1, 16):
        _add_guide(f"POS-{i:02d}", "CORE_ESSENTIAL_CTRL", "chr1", 100000 + i * 500, 1, 0, 500.0, -2.80 + rng.gauss(0.0, 0.15))

    _write_csv(
        data_dir / "sgrna_library_manifest.tsv",
        ["guide_id", "gene_symbol", "chromosome", "cut_site_bp", "perfect_match_loci", "one_mismatch_loci", "gc_content"],
        manifest_rows,
        delimiter="\t",
    )
    _write_csv(
        data_dir / "sgrna_counts.csv",
        ["guide_id", "gene_symbol", "plasmid_T0", "T14_rep1", "T14_rep2", "T14_rep3"],
        count_rows,
    )


def _solve_s5a(data_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    manifest = {r["guide_id"]: r for r in _read_csv(data_dir / "sgrna_library_manifest.tsv", delimiter="\t")}
    counts = _read_csv(data_dir / "sgrna_counts.csv")

    # Normalize each sample to total read depth (CPM + pseudocount 1)
    sample_cols = ["plasmid_T0", "T14_rep1", "T14_rep2", "T14_rep3"]
    totals = {col: sum(float(r[col]) for r in counts) for col in sample_cols}

    guide_lfc: dict[str, float] = {}
    for r in counts:
        gid = r["guide_id"]
        cpm_t0 = (float(r["plasmid_T0"]) / totals["plasmid_T0"]) * 1e6 + 1.0
        rep_lfcs = []
        for col in ("T14_rep1", "T14_rep2", "T14_rep3"):
            cpm_t14 = (float(r[col]) / totals[col]) * 1e6 + 1.0
            rep_lfcs.append(math.log2(cpm_t14 / cpm_t0))
        guide_lfc[gid] = _mean(rep_lfcs)

    # Center against non-targeting controls
    ntc_shift = _median([guide_lfc[r["guide_id"]] for r in counts if r["gene_symbol"] == "NON_TARGETING"])
    for gid in guide_lfc:
        guide_lfc[gid] -= ntc_shift

    target_genes = sorted({r["gene_symbol"] for r in counts if r["gene_symbol"].startswith("TGT-")})

    clean_gene_lfc: dict[str, float] = {}
    naive_mean_lfc: dict[str, float] = {}
    naive_med_lfc: dict[str, float] = {}
    t0_only_lfc: dict[str, float] = {}

    for gene in target_genes:
        g_rows = [r for r in counts if r["gene_symbol"] == gene]
        all_lfcs = [guide_lfc[r["guide_id"]] for r in g_rows]
        naive_mean_lfc[gene] = _mean(all_lfcs)
        naive_med_lfc[gene] = _median(all_lfcs)

        t0_ok = [guide_lfc[r["guide_id"]] for r in g_rows if float(r["plasmid_T0"]) >= 50.0]
        t0_only_lfc[gene] = _mean(t0_ok) if t0_ok else 0.0

        clean_ok = [
            guide_lfc[r["guide_id"]]
            for r in g_rows
            if float(r["plasmid_T0"]) >= 50.0
            and int(manifest[r["guide_id"]]["perfect_match_loci"]) == 1
            and int(manifest[r["guide_id"]]["one_mismatch_loci"]) <= 1
        ]
        clean_gene_lfc[gene] = _mean(clean_ok) if clean_ok else 0.0

    validated = sorted(g for g in target_genes if clean_gene_lfc[g] <= -1.2)
    strongest_val = min(clean_gene_lfc[g] for g in validated)
    ref = {
        "validated_essential_genes": validated,
        "strongest_validated_gene_log2fc": round(strongest_val, 4),
    }

    t1 = sorted(target_genes, key=lambda g: naive_mean_lfc[g])[:5]
    t2 = sorted(target_genes, key=lambda g: naive_med_lfc[g])[:5]
    t3 = sorted(target_genes, key=lambda g: t0_only_lfc[g])[:5]

    traps = {
        "naive_gene_mean_all_guides": {
            "validated_essential_genes": sorted(t1),
            "strongest_validated_gene_log2fc": round(naive_mean_lfc[t1[0]], 4),
        },
        "naive_gene_median_all_guides": {
            "validated_essential_genes": sorted(t2),
            "strongest_validated_gene_log2fc": round(naive_med_lfc[t2[0]], 4),
        },
        "t0_filter_only_no_alignment_qc": {
            "validated_essential_genes": sorted(t3),
            "strongest_validated_gene_log2fc": round(t0_only_lfc[t3[0]], 4),
        },
    }
    grader = {
        "type": "all_of",
        "config": {
            "pass_rule": "all",
            "children": [
                {
                    "type": "label_set_jaccard",
                    "config": {
                        "answer_field": "validated_essential_genes",
                        "ground_truth_labels": ref["validated_essential_genes"],
                        "scoring": {"pass_threshold": 0.99},
                        "expected_count": len(ref["validated_essential_genes"]),
                    },
                },
                {
                    "type": "numeric_tolerance",
                    "config": {
                        "ground_truth": {
                            "strongest_validated_gene_log2fc": ref["strongest_validated_gene_log2fc"]
                        },
                        "tolerances": {
                            "strongest_validated_gene_log2fc": {"type": "absolute", "value": 0.15}
                        },
                    },
                },
            ],
        },
    }
    return ref, grader, traps


# ---------------------------------------------------------------------------
# Task 5b (S5_causal_target_validation): Selective genetic dependency vs CN & sign confounding
# ---------------------------------------------------------------------------


def _gen_s5b(data_dir: Path, rng: random.Random) -> None:
    lines = [f"LIN-{i:02d}" for i in range(1, 41)]
    genes = [f"DEP-{i:02d}" for i in range(1, 31)]
    mut_lines = set(lines[:16])

    true_sl = {"DEP-06": -1.32, "DEP-19": -1.18, "DEP-27": -1.24}
    amplicon_cn = {"DEP-04", "DEP-09", "DEP-17", "DEP-25"}
    positive_rescue = {"DEP-12", "DEP-21"}
    pan_essential = {"DEP-02", "DEP-15", "DEP-28"}

    geno_rows = [
        {"cell_line_id": ln, "driver_mutation": "MUT_X" if ln in mut_lines else "WT"}
        for ln in lines
    ]
    crispr_rows: list[dict[str, Any]] = []
    rnai_rows: list[dict[str, Any]] = []
    cn_rows: list[dict[str, Any]] = []

    for ln in lines:
        is_mut = ln in mut_lines
        # Focal amplicon present in 14/16 MUT_X lines and 2/24 WT lines
        has_amplicon = (is_mut and int(ln.split("-")[1]) <= 14) or (
            not is_mut and int(ln.split("-")[1]) in (17, 18)
        )
        c_row: dict[str, Any] = {"cell_line_id": ln}
        r_row: dict[str, Any] = {"cell_line_id": ln}
        n_row: dict[str, Any] = {"cell_line_id": ln}
        for g in genes:
            if g in amplicon_cn:
                copies = rng.uniform(11.0, 15.5) if has_amplicon else rng.uniform(1.8, 2.3)
                # Pure Cas9 copy-number cutting toxicity; zero RNAi differential effect!
                crispr_val = -0.22 * (copies - 2.0) + rng.gauss(0.0, 0.11)
                rnai_val = -0.05 + rng.gauss(0.0, 0.12)
            elif g in true_sl:
                copies = rng.uniform(1.8, 2.3)
                delta = true_sl[g] if is_mut else 0.0
                crispr_val = -0.10 + delta + rng.gauss(0.0, 0.11)
                rnai_val = -0.08 + 0.88 * delta + rng.gauss(0.0, 0.12)
            elif g in positive_rescue:
                copies = rng.uniform(1.8, 2.3)
                # Inverted-sign proliferation enhancement / tumor-suppressor rescue in MUT_X
                delta = 1.68 if is_mut else 0.0
                crispr_val = 0.05 + delta + rng.gauss(0.0, 0.11)
                rnai_val = 0.04 + 0.85 * delta + rng.gauss(0.0, 0.12)
            elif g in pan_essential:
                copies = rng.uniform(1.8, 2.3)
                crispr_val = -2.15 + rng.gauss(0.0, 0.14)
                rnai_val = -1.90 + rng.gauss(0.0, 0.15)
            else:
                copies = rng.uniform(1.8, 2.4)
                crispr_val = rng.gauss(0.0, 0.16)
                rnai_val = rng.gauss(0.0, 0.16)
            c_row[g] = round(crispr_val, 4)
            r_row[g] = round(rnai_val, 4)
            n_row[g] = round(copies, 3)
        crispr_rows.append(c_row)
        rnai_rows.append(r_row)
        cn_rows.append(n_row)

    _write_csv(data_dir / "biomarker_genotypes.csv", ["cell_line_id", "driver_mutation"], geno_rows)
    _write_csv(data_dir / "crispr_gene_scores.csv", ["cell_line_id"] + genes, crispr_rows)
    _write_csv(data_dir / "rnai_knockdown_scores.csv", ["cell_line_id"] + genes, rnai_rows)
    _write_csv(data_dir / "copy_number_copies.csv", ["cell_line_id"] + genes, cn_rows)


def _solve_s5b(data_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    geno = {r["cell_line_id"]: r["driver_mutation"] for r in _read_csv(data_dir / "biomarker_genotypes.csv")}
    crispr = _read_csv(data_dir / "crispr_gene_scores.csv")
    rnai = {r["cell_line_id"]: r for r in _read_csv(data_dir / "rnai_knockdown_scores.csv")}
    cn = {r["cell_line_id"]: r for r in _read_csv(data_dir / "copy_number_copies.csv")}

    genes = [k for k in crispr[0].keys() if k != "cell_line_id"]
    lines = [r["cell_line_id"] for r in crispr]
    is_mut = [1.0 if geno[ln] == "MUT_X" else 0.0 for ln in lines]

    raw_delta: dict[str, float] = {}
    mut_only_mean: dict[str, float] = {}
    cn_adj_delta: dict[str, float] = {}
    cn_adj_abs_t: dict[str, float] = {}
    rnai_delta: dict[str, float] = {}

    for g in genes:
        y_c = [float(r[g]) for r in crispr]
        y_r = [float(rnai[ln][g]) for ln in lines]
        x_cn = [float(cn[ln][g]) for ln in lines]

        mut_c = [y_c[i] for i in range(len(lines)) if is_mut[i] == 1.0]
        wt_c = [y_c[i] for i in range(len(lines)) if is_mut[i] == 0.0]
        mut_r = [y_r[i] for i in range(len(lines)) if is_mut[i] == 1.0]
        wt_r = [y_r[i] for i in range(len(lines)) if is_mut[i] == 0.0]

        raw_delta[g] = _mean(mut_c) - _mean(wt_c)
        mut_only_mean[g] = _mean(mut_c)
        rnai_delta[g] = _mean(mut_r) - _mean(wt_r)

        # OLS: crispr_lfc ~ 1 + is_mut + copy_number
        x_mat = [[1.0, is_mut[i], x_cn[i]] for i in range(len(lines))]
        beta, resid = _ols_fit(x_mat, y_c)
        cn_adj_delta[g] = beta[1]
        # Compute CN-residualized Welch t-statistic
        _, y_cn_resid = _ols_fit([[1.0, x_cn[i]] for i in range(len(lines))], y_c)
        m_res = [y_cn_resid[i] for i in range(len(lines)) if is_mut[i] == 1.0]
        w_res = [y_cn_resid[i] for i in range(len(lines)) if is_mut[i] == 0.0]
        cn_adj_abs_t[g] = abs(_welch_t(m_res, w_res))

    selective_sl = sorted(
        g for g in genes if cn_adj_delta[g] < -0.75 and rnai_delta[g] < -0.60
    )
    strongest_delta = min(cn_adj_delta[g] for g in selective_sl)

    ref = {
        "selective_sl_targets": selective_sl,
        "top_sl_target_cn_adjusted_delta_lfc": round(strongest_delta, 4),
    }

    t1 = sorted(genes, key=lambda g: raw_delta[g])[:3]
    t2 = sorted(genes, key=lambda g: cn_adj_abs_t[g], reverse=True)[:3]
    t3 = sorted(genes, key=lambda g: mut_only_mean[g])[:3]

    traps = {
        "naive_raw_crispr_delta": {
            "selective_sl_targets": sorted(t1),
            "top_sl_target_cn_adjusted_delta_lfc": round(raw_delta[t1[0]], 4),
        },
        "unsigned_significance_ranking": {
            "selective_sl_targets": sorted(t2),
            "top_sl_target_cn_adjusted_delta_lfc": round(cn_adj_delta[t2[0]], 4),
        },
        "mut_only_mean_depletion": {
            "selective_sl_targets": sorted(t3),
            "top_sl_target_cn_adjusted_delta_lfc": round(mut_only_mean[t3[0]], 4),
        },
    }
    grader = {
        "type": "all_of",
        "config": {
            "pass_rule": "all",
            "children": [
                {
                    "type": "label_set_jaccard",
                    "config": {
                        "answer_field": "selective_sl_targets",
                        "ground_truth_labels": ref["selective_sl_targets"],
                        "scoring": {"pass_threshold": 0.99},
                        "expected_count": len(ref["selective_sl_targets"]),
                    },
                },
                {
                    "type": "numeric_tolerance",
                    "config": {
                        "ground_truth": {
                            "top_sl_target_cn_adjusted_delta_lfc": ref[
                                "top_sl_target_cn_adjusted_delta_lfc"
                            ]
                        },
                        "tolerances": {
                            "top_sl_target_cn_adjusted_delta_lfc": {
                                "type": "absolute",
                                "value": 0.14,
                            }
                        },
                    },
                },
            ],
        },
    }
    return ref, grader, traps


# ---------------------------------------------------------------------------
# Task 6 (S6_moa_pharmacodynamics): Multi-layer quantitative proteomics & PTM timecourse
# ---------------------------------------------------------------------------


def _gen_s6(data_dir: Path, rng: random.Random) -> None:
    pathways = [
        "MAPK_ERK_signaling",
        "oxidative_stress_NRF2",
        "cell_cycle_G1S",
        "ER_unfolded_protein_response",
        "mTOR_autophagy",
        "ribosome_biogenesis",
    ]
    timepoints = ["15m", "1h", "6h", "24h"]
    proteins = [f"PROT-{i:03d}" for i in range(1, 101)]

    prot_pw: dict[str, str] = {}
    for idx, p in enumerate(proteins):
        if p in ("PROT-042", "PROT-043", "PROT-044"):
            prot_pw[p] = "MAPK_ERK_signaling"
        elif 10 <= idx < 22:
            prot_pw[p] = "oxidative_stress_NRF2"
        elif 22 <= idx < 34:
            prot_pw[p] = "cell_cycle_G1S"
        elif 34 <= idx < 46:
            prot_pw[p] = "ER_unfolded_protein_response"
        else:
            prot_pw[p] = pathways[idx % len(pathways)]

    _write_csv(
        data_dir / "pathway_annotations.tsv",
        ["protein_id", "pathway"],
        [{"protein_id": p, "pathway": prot_pw[p]} for p in proteins],
        delimiter="\t",
    )

    global_rows: list[dict[str, Any]] = []
    for p in proteins:
        pw = prot_pw[p]
        for tp in timepoints:
            if p == "PROT-042":
                # Rapid selective target degradation starting at 1h -> deep loss by 6h & 24h
                mu = {"15m": -0.06, "1h": -1.45, "6h": -2.85, "24h": -2.95}[tp]
            elif pw == "oxidative_stress_NRF2":
                # Huge LATE secondary stress response at 24h (flat at 15m/1h!)
                mu = {"15m": 0.02, "1h": 0.08, "6h": 0.45, "24h": 3.35}[tp]
            elif pw == "cell_cycle_G1S":
                mu = {"15m": -0.01, "1h": -0.05, "6h": -0.55, "24h": -1.85}[tp]
            else:
                mu = 0.0
            reps = [round(mu + rng.gauss(0.0, 0.12), 4) for _ in range(3)]
            global_rows.append(
                {
                    "feature_id": p,
                    "protein_id": p,
                    "timepoint": tp,
                    "log2fc_rep1": reps[0],
                    "log2fc_rep2": reps[1],
                    "log2fc_rep3": reps[2],
                }
            )
    _write_csv(
        data_dir / "layer_global_proteome.csv",
        ["feature_id", "protein_id", "timepoint", "log2fc_rep1", "log2fc_rep2", "log2fc_rep3"],
        global_rows,
    )

    # Phosphoproteome: flat at 15m; downstream PROT-043/044 drop at 1h-6h; massive cell_cycle_G1S drop at 6h-24h
    phospho_rows: list[dict[str, Any]] = []
    for p in proteins[:80]:
        pw = prot_pw[p]
        sites = [f"{p}_S{110 + k * 45}" for k in range(2)]
        for site in sites:
            for tp in timepoints:
                if p in ("PROT-043", "PROT-044"):
                    mu = {"15m": -0.10, "1h": -1.25, "6h": -2.10, "24h": -2.20}[tp]
                elif pw == "cell_cycle_G1S":
                    mu = {"15m": -0.02, "1h": -0.18, "6h": -2.45, "24h": -2.90}[tp]
                else:
                    mu = 0.0
                reps = [round(mu + rng.gauss(0.0, 0.14), 4) for _ in range(3)]
                phospho_rows.append(
                    {
                        "feature_id": site,
                        "protein_id": p,
                        "timepoint": tp,
                        "log2fc_rep1": reps[0],
                        "log2fc_rep2": reps[1],
                        "log2fc_rep3": reps[2],
                    }
                )
    _write_csv(
        data_dir / "layer_phosphoproteome.csv",
        ["feature_id", "protein_id", "timepoint", "log2fc_rep1", "log2fc_rep2", "log2fc_rep3"],
        phospho_rows,
    )

    # Ubiquitin diGly (K-GG): ONLY layer that fires acutely at 15m — massive polyubiquitination on PROT-042!
    ub_rows: list[dict[str, Any]] = []
    ub_prots = proteins[:60]
    for p in ub_prots:
        ksites = [f"{p}_K112", f"{p}_K189", f"{p}_K245"] if p == "PROT-042" else [f"{p}_K88"]
        for site in ksites:
            for tp in timepoints:
                if p == "PROT-042":
                    mu = {"15m": 3.75, "1h": 3.15, "6h": 0.45, "24h": -0.10}[tp]
                elif prot_pw[p] == "oxidative_stress_NRF2":
                    mu = {"15m": 0.03, "1h": 0.05, "6h": 0.25, "24h": 0.75}[tp]
                else:
                    mu = 0.0
                reps = [round(mu + rng.gauss(0.0, 0.14), 4) for _ in range(3)]
                ub_rows.append(
                    {
                        "feature_id": site,
                        "protein_id": p,
                        "timepoint": tp,
                        "log2fc_rep1": reps[0],
                        "log2fc_rep2": reps[1],
                        "log2fc_rep3": reps[2],
                    }
                )
    _write_csv(
        data_dir / "layer_ubiquitin_diGly.csv",
        ["feature_id", "protein_id", "timepoint", "log2fc_rep1", "log2fc_rep2", "log2fc_rep3"],
        ub_rows,
    )


def _solve_s6(data_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    layer_files = {
        "global_proteome": data_dir / "layer_global_proteome.csv",
        "phosphoproteome": data_dir / "layer_phosphoproteome.csv",
        "ubiquitin_diGly": data_dir / "layer_ubiquitin_diGly.csv",
    }
    pw_map = {
        r["protein_id"]: r["pathway"]
        for r in _read_csv(data_dir / "pathway_annotations.tsv", delimiter="\t")
    }

    layer_data: dict[str, list[dict[str, Any]]] = {}
    for lname, path in layer_files.items():
        parsed = []
        for r in _read_csv(path):
            vals = [float(r["log2fc_rep1"]), float(r["log2fc_rep2"]), float(r["log2fc_rep3"])]
            parsed.append(
                {
                    "feature_id": r["feature_id"],
                    "protein_id": r["protein_id"],
                    "timepoint": r["timepoint"],
                    "mean_lfc": _mean(vals),
                }
            )
        layer_data[lname] = parsed

    # Identify earliest strong perturbation at 15m across all layers
    layer_15m_max = {
        lname: max(abs(r["mean_lfc"]) for r in rows if r["timepoint"] == "15m")
        for lname, rows in layer_data.items()
    }
    earliest_layer = max(layer_15m_max.keys(), key=lambda l: layer_15m_max[l])
    rows_15m = [r for r in layer_data[earliest_layer] if r["timepoint"] == "15m"]
    by_prot_15m: dict[str, list[float]] = defaultdict(list)
    for r in rows_15m:
        by_prot_15m[r["protein_id"]].append(r["mean_lfc"])
    primary_target = max(by_prot_15m.keys(), key=lambda p: abs(_mean(by_prot_15m[p])))
    target_15m_mean = round(_mean(by_prot_15m[primary_target]), 4)

    # Confirm subsequent degradation of primary_target in global_proteome at 6h
    g6_rows = [
        r for r in layer_data["global_proteome"]
        if r["protein_id"] == primary_target and r["timepoint"] == "6h"
    ]
    g6_lfc = g6_rows[0]["mean_lfc"]
    moa_letter = "C" if (earliest_layer == "ubiquitin_diGly" and g6_lfc < -1.5) else "A"

    ref = {
        "answer": moa_letter,
        "earliest_pd_layer": [earliest_layer],
        "primary_proximal_target": [primary_target],
        "target_15m_mean_log2fc": target_15m_mean,
    }

    # Trap 1: 24h global proteome focus (secondary oxidative stress NRF2!)
    g24 = [r for r in layer_data["global_proteome"] if r["timepoint"] == "24h"]
    top_g24 = max(g24, key=lambda r: abs(r["mean_lfc"]))
    t1_moa = "A" if pw_map[top_g24["protein_id"]] == "oxidative_stress_NRF2" else "D"

    # Trap 2: 6h phosphoproteome focus (secondary G1/S cell cycle arrest!)
    p6 = [r for r in layer_data["phosphoproteome"] if r["timepoint"] == "6h"]
    top_p6 = max(p6, key=lambda r: abs(r["mean_lfc"]))
    t2_moa = "B" if pw_map[top_p6["protein_id"]] == "cell_cycle_G1S" else "D"

    # Trap 3: Largest overall global proteome change across all timepoints ignoring PTM layers
    top_gall = max(layer_data["global_proteome"], key=lambda r: abs(r["mean_lfc"]))

    traps = {
        "late_24h_global_proteome_only": {
            "answer": t1_moa,
            "earliest_pd_layer": ["global_proteome"],
            "primary_proximal_target": [top_g24["protein_id"]],
            "target_15m_mean_log2fc": round(top_g24["mean_lfc"], 4),
        },
        "phosphoproteome_6h_secondary_arrest": {
            "answer": t2_moa,
            "earliest_pd_layer": ["phosphoproteome"],
            "primary_proximal_target": [top_p6["protein_id"]],
            "target_15m_mean_log2fc": round(top_p6["mean_lfc"], 4),
        },
        "global_proteome_max_all_timepoints": {
            "answer": "A",
            "earliest_pd_layer": ["global_proteome"],
            "primary_proximal_target": [top_gall["protein_id"]],
            "target_15m_mean_log2fc": round(top_gall["mean_lfc"], 4),
        },
    }
    grader = {
        "type": "all_of",
        "config": {
            "pass_rule": "all",
            "children": [
                {"type": "multiple_choice", "config": {"correct_answer": ref["answer"]}},
                {
                    "type": "label_set_jaccard",
                    "config": {
                        "answer_field": "earliest_pd_layer",
                        "ground_truth_labels": ref["earliest_pd_layer"],
                        "scoring": {"pass_threshold": 1.0},
                        "expected_count": 1,
                    },
                },
                {
                    "type": "label_set_jaccard",
                    "config": {
                        "answer_field": "primary_proximal_target",
                        "ground_truth_labels": ref["primary_proximal_target"],
                        "scoring": {"pass_threshold": 1.0},
                        "expected_count": 1,
                    },
                },
                {
                    "type": "numeric_tolerance",
                    "config": {
                        "ground_truth": {"target_15m_mean_log2fc": ref["target_15m_mean_log2fc"]},
                        "tolerances": {
                            "target_15m_mean_log2fc": {"type": "absolute", "value": 0.15}
                        },
                    },
                },
            ],
        },
    }
    return ref, grader, traps


# ---------------------------------------------------------------------------
# Task 7 (S7_compound_target_engagement): Competition chemoproteomics & affinity gap
# ---------------------------------------------------------------------------


def _gen_s7(data_dir: Path, rng: random.Random) -> None:
    doses = [0.0, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
    proteins = [f"PR-{i:03d}" for i in range(1, 86)]

    # 3 true high-affinity targets (IC50: 0.015, 0.025, 0.040 uM)
    high_aff = {"PR-019": 0.015, "PR-047": 0.025, "PR-068": 0.040}
    # 9 weak promiscuous micromolar binders (IC50: 2.4 to 12.0 uM -> sharp >55x affinity gap!)
    weak_binders = {
        "PR-005": 2.4,
        "PR-012": 3.1,
        "PR-024": 3.8,
        "PR-031": 4.5,
        "PR-040": 5.6,
        "PR-053": 6.8,
        "PR-061": 8.2,
        "PR-072": 10.5,
        "PR-080": 12.0,
    }
    # 12 super-abundant bead-binding background contaminants (100x-400x higher MS intensity, FLAT curve!)
    bead_contam = {f"PR-{i:03d}" for i in (2, 8, 14, 21, 28, 35, 42, 49, 56, 63, 70, 77)}

    ms_rows: list[dict[str, Any]] = []
    lys_rows: list[dict[str, Any]] = []

    for pid in proteins:
        if pid in high_aff:
            base_int = rng.uniform(1.2e7, 2.8e7)
            lys_int = base_int * rng.uniform(0.6, 1.2)
            fam = "protein_kinase"
            depl = round(rng.uniform(0.84, 0.92), 3)
            ic50 = high_aff[pid]
        elif pid in weak_binders:
            base_int = rng.uniform(2.5e7, 8.5e7)
            lys_int = base_int * rng.uniform(0.5, 1.1)
            fam = "protein_kinase"
            depl = round(rng.uniform(0.85, 0.94), 3)
            ic50 = weak_binders[pid]
        elif pid in bead_contam:
            # Huge pulldown intensity & apparent lysate enrichment, ZERO competition displacement!
            base_int = rng.uniform(1.8e9, 4.8e9)
            lys_int = base_int * rng.uniform(0.05, 0.12)
            fam = "chaperone_cytoskeletal"
            depl = round(rng.uniform(0.92, 0.98), 3)
            ic50 = None
        else:
            base_int = rng.uniform(1.5e6, 2.0e7)
            lys_int = base_int * rng.uniform(0.8, 2.5)
            fam = "metabolic_other"
            depl = round(rng.uniform(0.88, 0.97), 3)
            ic50 = None

        lys_rows.append(
            {
                "protein_id": pid,
                "protein_family": fam,
                "input_lysate_intensity": round(lys_int, 1),
                "flowthrough_pulldown_ratio": depl,
            }
        )
        peps = rng.randint(18, 45) if pid in bead_contam else rng.randint(6, 18)
        for dose in doses:
            if ic50 is None:
                rem = 1.0 + rng.gauss(0.0, 0.03)
            elif dose == 0.0:
                rem = 1.0
            else:
                # Residual binding on beads drops from 1.0 down to 0.04
                rem = 0.04 + 0.96 / (1.0 + (dose / ic50) ** 1.05)
            for rep in (1, 2):
                val = base_int * max(0.02, rem * (1.0 + rng.gauss(0.0, 0.03)))
                ms_rows.append(
                    {
                        "protein_id": pid,
                        "competitor_conc_uM": dose,
                        "replicate": rep,
                        "ms_intensity": round(val, 1),
                        "peptides_detected": peps,
                    }
                )

    _write_csv(
        data_dir / "pulldown_competition_ms.csv",
        ["protein_id", "competitor_conc_uM", "replicate", "ms_intensity", "peptides_detected"],
        ms_rows,
    )
    _write_csv(
        data_dir / "lysate_input_abundance.csv",
        ["protein_id", "protein_family", "input_lysate_intensity", "flowthrough_pulldown_ratio"],
        lys_rows,
    )


def _solve_s7(data_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    ms = _read_csv(data_dir / "pulldown_competition_ms.csv")
    lys = {r["protein_id"]: r for r in _read_csv(data_dir / "lysate_input_abundance.csv")}

    by_prot_dose: dict[str, dict[float, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in ms:
        by_prot_dose[r["protein_id"]][float(r["competitor_conc_uM"])].append(float(r["ms_intensity"]))

    pids = sorted(by_prot_dose.keys())
    ic50_map: dict[str, float] = {}
    rem30_map: dict[str, float] = {}
    raw0_map: dict[str, float] = {}
    enrich_map: dict[str, float] = {}

    for pid in pids:
        i0 = _mean(by_prot_dose[pid][0.0])
        raw0_map[pid] = i0
        enrich_map[pid] = i0 / float(lys[pid]["input_lysate_intensity"])
        doses = sorted(d for d in by_prot_dose[pid].keys() if d > 0.0)
        rems = [_mean(by_prot_dose[pid][d]) / i0 for d in doses]
        rem30_map[pid] = rems[-1]
        if rem30_map[pid] < 0.50:
            cross = _log_interp_crossing(doses, rems, 0.50, decreasing=True)
            if cross is not None:
                ic50_map[pid] = cross

    # Sort all displaceable binders by IC50 and locate the sharp largest log-fold affinity gap
    displaced_sorted = sorted(ic50_map.items(), key=lambda kv: kv[1])
    best_gap_idx = max(
        range(len(displaced_sorted) - 1),
        key=lambda i: displaced_sorted[i + 1][1] / displaced_sorted[i][1],
    )
    high_aff_list = sorted(p for p, _ in displaced_sorted[: best_gap_idx + 1])
    gap_fold = displaced_sorted[best_gap_idx + 1][1] / displaced_sorted[best_gap_idx][1]
    most_potent = displaced_sorted[0][1]

    ref = {
        "high_affinity_targets": high_aff_list,
        "affinity_gap_fold": round(gap_fold, 2),
        "most_potent_target_ic50_uM": round(most_potent, 4),
    }

    # Trap 1: Top 3 by raw 0 uM pulldown MS intensity (bead-binding contaminants!)
    t1 = sorted(pids, key=lambda p: raw0_map[p], reverse=True)[:3]
    # Trap 2: Single high-dose (30 uM) >50% displacement without IC50 gap triage
    t2 = sorted(p for p in pids if rem30_map[p] < 0.50)
    # Trap 3: Top 3 by raw enrichment over lysate without competition curve
    t3 = sorted(pids, key=lambda p: enrich_map[p], reverse=True)[:3]

    traps = {
        "top_raw_pulldown_abundance": {
            "high_affinity_targets": sorted(t1),
            "affinity_gap_fold": 1.0,
            "most_potent_target_ic50_uM": 30.0,
        },
        "single_30uM_displacement_no_affinity_gap": {
            "high_affinity_targets": t2,
            "affinity_gap_fold": 1.2,
            "most_potent_target_ic50_uM": round(most_potent, 4),
        },
        "lysate_enrichment_without_competition": {
            "high_affinity_targets": sorted(t3),
            "affinity_gap_fold": 1.0,
            "most_potent_target_ic50_uM": 30.0,
        },
    }
    grader = {
        "type": "all_of",
        "config": {
            "pass_rule": "all",
            "children": [
                {
                    "type": "label_set_jaccard",
                    "config": {
                        "answer_field": "high_affinity_targets",
                        "ground_truth_labels": ref["high_affinity_targets"],
                        "scoring": {"pass_threshold": 0.99},
                        "expected_count": len(ref["high_affinity_targets"]),
                    },
                },
                {
                    "type": "numeric_tolerance",
                    "config": {
                        "ground_truth": {
                            "affinity_gap_fold": ref["affinity_gap_fold"],
                            "most_potent_target_ic50_uM": ref["most_potent_target_ic50_uM"],
                        },
                        "tolerances": {
                            "affinity_gap_fold": {"type": "relative", "value": 0.25},
                            "most_potent_target_ic50_uM": {"type": "relative", "value": 0.20},
                        },
                    },
                },
            ],
        },
    }
    return ref, grader, traps


# ---------------------------------------------------------------------------
# Task 8a (S8_developability_safety): Multi-species DMPK, unbound NOAEL, MIST & SMILES
# ---------------------------------------------------------------------------


def _gen_s8a(data_dir: Path, rng: random.Random) -> None:
    # Real, RDKit-valid small-molecule SMILES with exact molecular weights & Ertl TPSA
    candidates = [
        {
            # Furan-containing scaffold: reactive GSH adduct + low unbound margin + human MIST gap, yet #1 cellular potency
            "candidate_id": "DEV-A",
            "smiles": "Cc1cc(C(=O)Nc2ccc(F)c(OC)c2)n(Cc3ccco3)n1",
            "mw": 329.33,
            "clogp": 3.15,
            "tpsa": 69.29,
            "hbd": 1,
            "potency_cellular_ic50_nM": 8.5,
            "predicted_human_eff_free_cmax_nM": 42.0,
            "ames_result": "negative",
            "herg_ic50_uM": 18.5,
        },
        {
            # Quinazoline scaffold: highest TOTAL plasma NOAEL margin (~25x), BUT 11x interspecies PPB shift
            # collapses unbound NOAEL margin to ~2.1x AND major human metabolite M-B1 (34%) is absent in rat/dog!
            "candidate_id": "DEV-B",
            "smiles": "COc1ccc(-c2nc(N4CCOCC4)c3ccccc3n2)cc1C(=O)N(C)C",
            "mw": 392.46,
            "clogp": 3.42,
            "tpsa": 67.79,
            "hbd": 0,
            "potency_cellular_ic50_nM": 22.0,
            "predicted_human_eff_free_cmax_nM": 95.0,
            "ames_result": "negative",
            "herg_ic50_uM": 24.0,
        },
        {
            # Clean fluorinated pyridine-carboxamide: modest total margin (~14.5x), strong balanced unbound NOAEL margin (~17.5x),
            # full MIST coverage in both rat & dog, clean hERG (>250x free), negative Ames & GSH!
            "candidate_id": "DEV-C",
            "smiles": "Cc1cncc(C(=O)Nc2ccc(F)cc2N3CCC(O)CC3)c1",
            "mw": 329.38,
            "clogp": 2.48,
            "tpsa": 65.46,
            "hbd": 2,
            "potency_cellular_ic50_nM": 28.0,
            "predicted_human_eff_free_cmax_nM": 110.0,
            "ames_result": "negative",
            "herg_ic50_uM": 32.0,
        },
        {
            # Nitroaromatic + N-methylpiperazine: highest UNBOUND general-tox NOAEL margin (~22x),
            # BUT fails Ames positive + nitroaromatic structural alert + severe hERG liability (2.5x free margin!)
            "candidate_id": "DEV-D",
            "smiles": "CCOc1ccc(NC(=O)c2ccc([N+](=O)[O-])cc2)cc1N3CCN(C)CC3",
            "mw": 384.44,
            "clogp": 3.05,
            "tpsa": 87.95,
            "hbd": 1,
            "potency_cellular_ic50_nM": 31.0,
            "predicted_human_eff_free_cmax_nM": 180.0,
            "ames_result": "positive",
            "herg_ic50_uM": 0.45,
        },
    ]

    _write_csv(
        data_dir / "candidate_structures.csv",
        [
            "candidate_id",
            "smiles",
            "mw",
            "clogp",
            "tpsa",
            "hbd",
            "potency_cellular_ic50_nM",
            "predicted_human_eff_free_cmax_nM",
            "ames_result",
            "herg_ic50_uM",
        ],
        candidates,
    )

    pk_rows: list[dict[str, Any]] = []
    # Exact PK & PPB rows (small deterministic jitter kept within realistic analytical precision)
    pk_table = {
        "DEV-A": {
            "human": {"fu": 0.045, "cl": 14.2, "f_pct": 42.0, "eff_tot": round(42.0 / 0.045, 1)},
            "rat": {"fu": 0.032, "cl": 38.0, "f_pct": 35.0, "noael_tot": 6200.0},
            "dog": {"fu": 0.028, "cl": 22.0, "f_pct": 40.0, "noael_tot": 5250.0},
        },
        "DEV-B": {
            "human": {"fu": 0.095, "cl": 6.8, "f_pct": 64.0, "eff_tot": round(95.0 / 0.095, 1)},
            "rat": {"fu": 0.008, "cl": 12.5, "f_pct": 58.0, "noael_tot": 25000.0},
            "dog": {"fu": 0.009, "cl": 9.4, "f_pct": 61.0, "noael_tot": 26500.0},
        },
        "DEV-C": {
            "human": {"fu": 0.052, "cl": 7.4, "f_pct": 68.0, "eff_tot": round(110.0 / 0.052, 1)},
            "rat": {"fu": 0.064, "cl": 18.0, "f_pct": 54.0, "noael_tot": 30200.0},
            "dog": {"fu": 0.059, "cl": 11.2, "f_pct": 62.0, "noael_tot": 33400.0},
        },
        "DEV-D": {
            "human": {"fu": 0.060, "cl": 8.1, "f_pct": 59.0, "eff_tot": round(180.0 / 0.060, 1)},
            "rat": {"fu": 0.066, "cl": 15.6, "f_pct": 55.0, "noael_tot": 60500.0},
            "dog": {"fu": 0.062, "cl": 10.8, "f_pct": 60.0, "noael_tot": 64800.0},
        },
    }
    for cid in ("DEV-A", "DEV-B", "DEV-C", "DEV-D"):
        for sp in ("rat", "dog", "human"):
            entry = pk_table[cid][sp]
            pk_rows.append(
                {
                    "candidate_id": cid,
                    "species": sp,
                    "fu_plasma": entry["fu"],
                    "cl_ml_min_kg": entry["cl"],
                    "oral_bioavailability_pct": entry["f_pct"],
                    "noael_total_cmax_nM": entry.get("noael_tot", "NA"),
                    "predicted_human_eff_total_cmax_nM": entry.get("eff_tot", "NA"),
                }
            )
    _write_csv(
        data_dir / "multispecies_pk_ppb.csv",
        [
            "candidate_id",
            "species",
            "fu_plasma",
            "cl_ml_min_kg",
            "oral_bioavailability_pct",
            "noael_total_cmax_nM",
            "predicted_human_eff_total_cmax_nM",
        ],
        pk_rows,
    )

    met_rows = [
        {"candidate_id": "DEV-A", "metabolite_id": "M-A1", "pct_total_drug_related_human": 11.5, "pct_total_drug_related_rat": 14.0, "pct_total_drug_related_dog": 12.8, "gsh_conjugate_adduct": "negative"},
        {"candidate_id": "DEV-A", "metabolite_id": "M-A2", "pct_total_drug_related_human": 22.4, "pct_total_drug_related_rat": 0.7, "pct_total_drug_related_dog": 1.2, "gsh_conjugate_adduct": "positive"},
        {"candidate_id": "DEV-B", "metabolite_id": "M-B1", "pct_total_drug_related_human": 34.2, "pct_total_drug_related_rat": 0.4, "pct_total_drug_related_dog": 0.8, "gsh_conjugate_adduct": "negative"},
        {"candidate_id": "DEV-B", "metabolite_id": "M-B2", "pct_total_drug_related_human": 8.1, "pct_total_drug_related_rat": 12.5, "pct_total_drug_related_dog": 10.9, "gsh_conjugate_adduct": "negative"},
        {"candidate_id": "DEV-C", "metabolite_id": "M-C1", "pct_total_drug_related_human": 14.6, "pct_total_drug_related_rat": 18.2, "pct_total_drug_related_dog": 16.4, "gsh_conjugate_adduct": "negative"},
        {"candidate_id": "DEV-C", "metabolite_id": "M-C2", "pct_total_drug_related_human": 6.2, "pct_total_drug_related_rat": 8.4, "pct_total_drug_related_dog": 7.1, "gsh_conjugate_adduct": "negative"},
        {"candidate_id": "DEV-D", "metabolite_id": "M-D1", "pct_total_drug_related_human": 15.8, "pct_total_drug_related_rat": 19.0, "pct_total_drug_related_dog": 17.5, "gsh_conjugate_adduct": "negative"},
    ]
    _write_csv(
        data_dir / "metabolite_profiling.csv",
        [
            "candidate_id",
            "metabolite_id",
            "pct_total_drug_related_human",
            "pct_total_drug_related_rat",
            "pct_total_drug_related_dog",
            "gsh_conjugate_adduct",
        ],
        met_rows,
    )
    # Use rng trivially to keep signature uniform
    _ = rng.random()


def _solve_s8a(data_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    structs = {r["candidate_id"]: r for r in _read_csv(data_dir / "candidate_structures.csv")}
    pk_rows = _read_csv(data_dir / "multispecies_pk_ppb.csv")
    met_rows = _read_csv(data_dir / "metabolite_profiling.csv")

    pk_by_c_sp = {(r["candidate_id"], r["species"]): r for r in pk_rows}
    mets_by_c: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in met_rows:
        mets_by_c[r["candidate_id"]].append(r)

    cids = ["DEV-A", "DEV-B", "DEV-C", "DEV-D"]
    letter_map = {"DEV-A": "A", "DEV-B": "B", "DEV-C": "C", "DEV-D": "D"}

    min_unbound_margin: dict[str, float] = {}
    min_total_margin: dict[str, float] = {}
    herg_free_margin: dict[str, float] = {}
    qualifies: dict[str, bool] = {}

    for cid in cids:
        st = structs[cid]
        hum_pk = pk_by_c_sp[(cid, "human")]
        hum_free = float(st["predicted_human_eff_free_cmax_nM"])
        hum_tot = float(hum_pk["predicted_human_eff_total_cmax_nM"])

        u_margins = []
        t_margins = []
        for sp in ("rat", "dog"):
            sp_pk = pk_by_c_sp[(cid, sp)]
            noael_tot = float(sp_pk["noael_total_cmax_nM"])
            noael_free = noael_tot * float(sp_pk["fu_plasma"])
            u_margins.append(noael_free / hum_free)
            t_margins.append(noael_tot / hum_tot)

        min_unbound_margin[cid] = min(u_margins)
        min_total_margin[cid] = min(t_margins)
        herg_free_margin[cid] = (float(st["herg_ic50_uM"]) * 1000.0) / hum_free

        # MIST coverage: every human metabolite >= 10% must be covered (>= 5% / at least half human %) in >= 1 tox species
        mist_ok = True
        gsh_ok = True
        for m in mets_by_c[cid]:
            if m["gsh_conjugate_adduct"].strip().lower() == "positive":
                gsh_ok = False
            h_pct = float(m["pct_total_drug_related_human"])
            if h_pct >= 10.0:
                r_pct = float(m["pct_total_drug_related_rat"])
                d_pct = float(m["pct_total_drug_related_dog"])
                if max(r_pct, d_pct) < 0.5 * h_pct:
                    mist_ok = False

        ames_ok = st["ames_result"].strip().lower() == "negative"
        nitro_alert = "[N+](=O)[O-]" in st["smiles"]
        qualifies[cid] = (
            min_unbound_margin[cid] >= 10.0
            and herg_free_margin[cid] >= 30.0
            and mist_ok
            and gsh_ok
            and ames_ok
            and not nitro_alert
        )

    winners = [c for c in cids if qualifies[c]]
    assert len(winners) == 1
    winner = winners[0]

    ref = {
        "answer": letter_map[winner],
        "min_unbound_cmax_margin_DEV_A": round(min_unbound_margin["DEV-A"], 2),
        "min_unbound_cmax_margin_DEV_B": round(min_unbound_margin["DEV-B"], 2),
        "min_unbound_cmax_margin_DEV_C": round(min_unbound_margin["DEV-C"], 2),
        "min_unbound_cmax_margin_DEV_D": round(min_unbound_margin["DEV-D"], 2),
    }

    t1_c = max(cids, key=lambda c: min_total_margin[c])
    t2_c = max(cids, key=lambda c: min_unbound_margin[c])
    t3_c = min(cids, key=lambda c: float(structs[c]["potency_cellular_ic50_nM"]))

    traps = {
        "naive_total_plasma_noael_margin": {
            "answer": letter_map[t1_c],
            "min_unbound_cmax_margin_DEV_A": round(min_total_margin["DEV-A"], 2),
            "min_unbound_cmax_margin_DEV_B": round(min_total_margin["DEV-B"], 2),
            "min_unbound_cmax_margin_DEV_C": round(min_total_margin["DEV-C"], 2),
            "min_unbound_cmax_margin_DEV_D": round(min_total_margin["DEV-D"], 2),
        },
        "unbound_general_tox_ignoring_herg_ames": {
            "answer": letter_map[t2_c],
            "min_unbound_cmax_margin_DEV_A": ref["min_unbound_cmax_margin_DEV_A"],
            "min_unbound_cmax_margin_DEV_B": ref["min_unbound_cmax_margin_DEV_B"],
            "min_unbound_cmax_margin_DEV_C": ref["min_unbound_cmax_margin_DEV_C"],
            "min_unbound_cmax_margin_DEV_D": ref["min_unbound_cmax_margin_DEV_D"],
        },
        "potency_first_ignoring_safety": {
            "answer": letter_map[t3_c],
            "min_unbound_cmax_margin_DEV_A": ref["min_unbound_cmax_margin_DEV_A"],
            "min_unbound_cmax_margin_DEV_B": ref["min_unbound_cmax_margin_DEV_B"],
            "min_unbound_cmax_margin_DEV_C": ref["min_unbound_cmax_margin_DEV_C"],
            "min_unbound_cmax_margin_DEV_D": ref["min_unbound_cmax_margin_DEV_D"],
        },
    }
    grader = {
        "type": "all_of",
        "config": {
            "pass_rule": "all",
            "children": [
                {"type": "multiple_choice", "config": {"correct_answer": ref["answer"]}},
                {
                    "type": "numeric_tolerance",
                    "config": {
                        "ground_truth": {
                            "min_unbound_cmax_margin_DEV_A": ref["min_unbound_cmax_margin_DEV_A"],
                            "min_unbound_cmax_margin_DEV_B": ref["min_unbound_cmax_margin_DEV_B"],
                            "min_unbound_cmax_margin_DEV_C": ref["min_unbound_cmax_margin_DEV_C"],
                            "min_unbound_cmax_margin_DEV_D": ref["min_unbound_cmax_margin_DEV_D"],
                        },
                        "tolerances": {
                            "min_unbound_cmax_margin_DEV_A": {"type": "relative", "value": 0.08},
                            "min_unbound_cmax_margin_DEV_B": {"type": "relative", "value": 0.08},
                            "min_unbound_cmax_margin_DEV_C": {"type": "relative", "value": 0.08},
                            "min_unbound_cmax_margin_DEV_D": {"type": "relative", "value": 0.08},
                        },
                    },
                },
            ],
        },
    }
    return ref, grader, traps


# ---------------------------------------------------------------------------
# Task 8b (S8_developability_safety): IMAGE-ONLY Multiplex IF Safety/Activity Panel
# ---------------------------------------------------------------------------

_IF_TILE_W = 144
_IF_TILE_H = 166
_IF_COL_X0 = [156 + j * 154 for j in range(5)]
_IF_ROW_Y0 = [58, 244]
_IF_COL_NAMES = ["VEHICLE", "CAND-1", "CAND-2", "CAND-3", "CAND-4"]
_IF_ROW_NAMES = ["disease_model", "healthy_tissue"]


def _gen_s8b(data_dir: Path, rng: random.Random) -> None:
    canvas = _RGBCanvas(936, 456, bg=(10, 12, 16))
    canvas.draw_text(
        18,
        10,
        "MULTIPLEX IF PANEL  |  BLUE: NUCLEI  GREEN: PATHOLOGY  RED: INJURY",
        (225, 232, 240),
        scale=2,
    )
    for col_idx, name in enumerate(_IF_COL_NAMES):
        x0 = _IF_COL_X0[col_idx]
        canvas.draw_text(x0 + 24, 38, name, (215, 224, 235), scale=2)

    canvas.draw_text(18, 120, "DISEASE", (175, 230, 185), scale=2)
    canvas.draw_text(18, 140, "MODEL", (175, 230, 185), scale=2)
    canvas.draw_text(18, 306, "HEALTHY", (235, 185, 185), scale=2)
    canvas.draw_text(18, 326, "TISSUE", (235, 185, 185), scale=2)

    # Bottom scale bar outside tiles
    canvas.fill_rect(760, 434, 830, 438, (235, 235, 235))
    canvas.draw_text(840, 428, "100 UM", (220, 226, 232), scale=2)

    # Per-condition fluorescence parameters (decisive signal exists ONLY in rendered pixels!)
    # VEHICLE: intact disease nuclei + intense green pathology; intact healthy nuclei + low red baseline
    # CAND-1: inactive (disease green stays intense, healthy tissue clean)
    # CAND-2: strong disease green clearance & nuclei preserved, BUT severe healthy-tissue red injury + nuclear loss!
    # CAND-3: TRUE CLEAN WINNER (strong disease green clearance + intact nuclei, clean healthy nuclei + low red!)
    # CAND-4: pan-toxic necrotic wipeout (lowest disease green ONLY because nuclei are wiped out; severe healthy wipeout + red!)
    cond_params = {
        "VEHICLE": {"d_nuc": 28, "d_g": 195.0, "h_nuc": 30, "h_r": 12.0},
        "CAND-1":  {"d_nuc": 28, "d_g": 185.0, "h_nuc": 30, "h_r": 11.0},
        "CAND-2":  {"d_nuc": 27, "d_g": 22.0,  "h_nuc": 13, "h_r": 215.0},
        "CAND-3":  {"d_nuc": 28, "d_g": 28.0,  "h_nuc": 30, "h_r": 14.0},
        "CAND-4":  {"d_nuc": 5,  "d_g": 12.0,  "h_nuc": 6,  "h_r": 185.0},
    }

    for col_idx, cname in enumerate(_IF_COL_NAMES):
        p = cond_params[cname]
        # Row 0: Disease Model (Blue nuclei + Green pathology halos)
        x0, y0 = _IF_COL_X0[col_idx], _IF_ROW_Y0[0]
        clip = (x0 + 1, y0 + 1, x0 + _IF_TILE_W - 1, y0 + _IF_TILE_H - 1)
        canvas.fill_rect(x0, y0, x0 + _IF_TILE_W, y0 + _IF_TILE_H, (6, 8, 12))
        for _ in range(p["d_nuc"]):
            cx = rng.uniform(x0 + 14, x0 + _IF_TILE_W - 14)
            cy = rng.uniform(y0 + 14, y0 + _IF_TILE_H - 14)
            # Green pathology cytoplasm/matrix signal around diseased cells
            if p["d_g"] > 0:
                canvas.add_gaussian_blob(
                    cx + rng.uniform(-3.0, 3.0),
                    cy + rng.uniform(-3.0, 3.0),
                    sigma=rng.uniform(7.5, 9.5),
                    amp_rgb=(0.0, p["d_g"] * rng.uniform(0.88, 1.12), 0.0),
                    clip=clip,
                )
            # DAPI blue nucleus (compensated blue channel)
            canvas.add_gaussian_blob(
                cx,
                cy,
                sigma=rng.uniform(3.4, 4.2),
                amp_rgb=(8.0, 10.0, rng.uniform(215.0, 248.0)),
                clip=clip,
            )
        canvas.draw_border(x0, y0, x0 + _IF_TILE_W, y0 + _IF_TILE_H, (74, 80, 92))

        # Row 1: Healthy Tissue (Blue nuclei + Red injury puncta)
        x0, y0 = _IF_COL_X0[col_idx], _IF_ROW_Y0[1]
        clip = (x0 + 1, y0 + 1, x0 + _IF_TILE_W - 1, y0 + _IF_TILE_H - 1)
        canvas.fill_rect(x0, y0, x0 + _IF_TILE_W, y0 + _IF_TILE_H, (6, 8, 12))
        for _ in range(p["h_nuc"]):
            cx = rng.uniform(x0 + 14, x0 + _IF_TILE_W - 14)
            cy = rng.uniform(y0 + 14, y0 + _IF_TILE_H - 14)
            canvas.add_gaussian_blob(
                cx,
                cy,
                sigma=rng.uniform(3.4, 4.2),
                amp_rgb=(8.0, 10.0, rng.uniform(215.0, 248.0)),
                clip=clip,
            )
        # Red tissue injury foci (spread across damaged tissue independent of surviving nuclei count)
        n_red_foci = 24 if p["h_r"] > 50.0 else 10
        for _ in range(n_red_foci):
            cx = rng.uniform(x0 + 14, x0 + _IF_TILE_W - 14)
            cy = rng.uniform(y0 + 14, y0 + _IF_TILE_H - 14)
            canvas.add_gaussian_blob(
                cx,
                cy,
                sigma=rng.uniform(7.0, 9.0),
                amp_rgb=(p["h_r"] * rng.uniform(0.88, 1.12), 0.0, 0.0),
                clip=clip,
            )
        canvas.draw_border(x0, y0, x0 + _IF_TILE_W, y0 + _IF_TILE_H, (74, 80, 92))

    png_path = data_dir / "if_microscopy_panel.png"
    png_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.write_bytes(canvas.to_png_bytes())

    # Strictly neutral acquisition metadata ONLY (zero intensity values, zero labels/answers!)
    _write_json(
        data_dir / "imaging_assay_metadata.json",
        {
            "assay_type": "multiplex_immunofluorescence_microscopy",
            "image_file": "if_microscopy_panel.png",
            "image_dimensions_px": {"width": 936, "height": 456},
            "magnification": "20x",
            "scale_um_per_px": 1.43,
            "channels": {
                "blue": "DAPI nuclear stain (viable cell count / tissue integrity)",
                "green": "Disease pathology biomarker (Target-P)",
                "red": "Healthy-tissue injury / apoptosis biomarker (Cleaved-Casp3)",
            },
            "rows": _IF_ROW_NAMES,
            "columns": _IF_COL_NAMES,
        },
    )


def _tile_channel_means(
    width: int, rgb_bytes: bytes, x0: int, y0: int, w: int, h: int, inset: int = 4
) -> tuple[float, float, float]:
    stride = width * 3
    sr = sg = sb = 0
    count = 0
    for y in range(y0 + inset, y0 + h - inset):
        row_off = y * stride
        for x in range(x0 + inset, x0 + w - inset):
            idx = row_off + x * 3
            sr += rgb_bytes[idx]
            sg += rgb_bytes[idx + 1]
            sb += rgb_bytes[idx + 2]
            count += 1
    return sr / count, sg / count, sb / count


def _solve_s8b(data_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    width, _height, rgb_bytes = _read_png_rgb(data_dir / "if_microscopy_panel.png")

    stats: dict[str, dict[str, tuple[float, float, float]]] = {}
    for col_idx, cname in enumerate(_IF_COL_NAMES):
        x0 = _IF_COL_X0[col_idx]
        dis_rgb = _tile_channel_means(width, rgb_bytes, x0, _IF_ROW_Y0[0], _IF_TILE_W, _IF_TILE_H)
        hea_rgb = _tile_channel_means(width, rgb_bytes, x0, _IF_ROW_Y0[1], _IF_TILE_W, _IF_TILE_H)
        stats[cname] = {"disease": dis_rgb, "healthy": hea_rgb}

    veh_d_g = stats["VEHICLE"]["disease"][1]
    veh_d_b = stats["VEHICLE"]["disease"][2]
    veh_h_r = stats["VEHICLE"]["healthy"][0]
    veh_h_b = stats["VEHICLE"]["healthy"][2]

    cands = ["CAND-1", "CAND-2", "CAND-3", "CAND-4"]
    letter_map = {"CAND-1": "A", "CAND-2": "B", "CAND-3": "C", "CAND-4": "D"}

    metrics: dict[str, dict[str, float]] = {}
    for c in cands:
        metrics[c] = {
            "d_green_pct_veh": 100.0 * stats[c]["disease"][1] / veh_d_g,
            "d_blue_pct_veh": 100.0 * stats[c]["disease"][2] / veh_d_b,
            "h_red_fold_veh": stats[c]["healthy"][0] / veh_h_r,
            "h_blue_pct_veh": 100.0 * stats[c]["healthy"][2] / veh_h_b,
        }

    # Winner: strong disease green clearance (<30% of vehicle), intact disease & healthy nuclei (>70% of vehicle),
    # AND baseline-low healthy red injury (<2.0x vehicle)
    clean_winners = [
        c
        for c in cands
        if metrics[c]["d_green_pct_veh"] < 30.0
        and metrics[c]["d_blue_pct_veh"] > 70.0
        and metrics[c]["h_blue_pct_veh"] > 70.0
        and metrics[c]["h_red_fold_veh"] < 2.0
    ]
    assert len(clean_winners) == 1
    winner = clean_winners[0]
    max_red_fold = max(metrics[c]["h_red_fold_veh"] for c in cands)

    ref = {
        "answer": letter_map[winner],
        "winner_disease_green_pct_of_vehicle": round(metrics[winner]["d_green_pct_veh"], 2),
        "max_healthy_red_fold_vs_vehicle": round(max_red_fold, 2),
    }

    # Trap 1: Lowest disease green intensity ignoring nuclear viability and healthy tissue -> picks CAND-4
    t1_c = min(cands, key=lambda c: metrics[c]["d_green_pct_veh"])
    # Trap 2: Disease efficacy with intact nuclei ignoring healthy-tissue red injury -> picks CAND-2
    t2_c = min(
        [c for c in cands if metrics[c]["d_blue_pct_veh"] > 70.0],
        key=lambda c: metrics[c]["d_green_pct_veh"],
    )
    # Trap 3: Lowest healthy red injury ignoring disease efficacy -> picks CAND-1
    t3_c = min(cands, key=lambda c: metrics[c]["h_red_fold_veh"])

    traps = {
        "lowest_disease_green_only": {
            "answer": letter_map[t1_c],
            "winner_disease_green_pct_of_vehicle": round(metrics[t1_c]["d_green_pct_veh"], 2),
            "max_healthy_red_fold_vs_vehicle": round(max_red_fold, 2),
        },
        "disease_row_only_ignore_healthy_injury": {
            "answer": letter_map[t2_c],
            "winner_disease_green_pct_of_vehicle": round(metrics[t2_c]["d_green_pct_veh"], 2),
            "max_healthy_red_fold_vs_vehicle": round(max_red_fold, 2),
        },
        "cleanest_healthy_tissue_ignore_efficacy": {
            "answer": letter_map[t3_c],
            "winner_disease_green_pct_of_vehicle": round(metrics[t3_c]["d_green_pct_veh"], 2),
            "max_healthy_red_fold_vs_vehicle": round(max_red_fold, 2),
        },
    }
    grader = {
        "type": "all_of",
        "config": {
            "pass_rule": "all",
            "children": [
                {"type": "multiple_choice", "config": {"correct_answer": ref["answer"]}},
                {
                    "type": "numeric_tolerance",
                    "config": {
                        "ground_truth": {
                            "winner_disease_green_pct_of_vehicle": ref[
                                "winner_disease_green_pct_of_vehicle"
                            ],
                            "max_healthy_red_fold_vs_vehicle": ref[
                                "max_healthy_red_fold_vs_vehicle"
                            ],
                        },
                        "tolerances": {
                            "winner_disease_green_pct_of_vehicle": {
                                "type": "absolute",
                                "value": 6.0,
                            },
                            "max_healthy_red_fold_vs_vehicle": {
                                "type": "relative",
                                "value": 0.25,
                            },
                        },
                    },
                },
            ],
        },
    }
    return ref, grader, traps


# ---------------------------------------------------------------------------
# Task 9 (S9_translational_efficacy): Longitudinal xenograft + Brightfield spheroid PNG
# ---------------------------------------------------------------------------

_SPH_TILE_W = 164
_SPH_TILE_H = 172
_SPH_COL_X0 = [20 + j * 176 for j in range(5)]
_SPH_ROW_Y0 = 60
_SPH_ARMS = ["ARM-0", "ARM-1", "ARM-2", "ARM-3", "ARM-4"]


def _gen_s9(data_dir: Path, rng: random.Random) -> None:
    days = [0, 3, 7, 10, 14, 17, 21, 24, 28]
    rows: list[dict[str, Any]] = []

    def _add_mouse(arm: str, m_idx: int, vols: list[float], bw_drop_pct: float = 0.0) -> None:
        mid = f"{arm}-M{m_idx:02d}"
        bw0 = round(21.5 + rng.gauss(0.0, 0.8), 2)
        euthanized = False
        for d, v in zip(days, vols):
            if euthanized:
                continue
            vol_obs = max(12.0, round(v * (1.0 + rng.gauss(0.0, 0.035)), 1))
            bw = round(bw0 * (1.0 - bw_drop_pct * (d / 28.0) + rng.gauss(0.0, 0.01)), 2)
            status = "euthanized_tumor_burden" if vol_obs >= 1500.0 else "alive"
            rows.append(
                {
                    "arm_id": arm,
                    "animal_id": mid,
                    "day": d,
                    "tumor_volume_mm3": vol_obs,
                    "body_weight_g": bw,
                    "animal_status": status,
                }
            )
            if status != "alive":
                euthanized = True

    # ARM-0 (Vehicle): rapid progression, humane euthanasia by Day 17-24
    for m in range(1, 11):
        v0 = 160.0 + rng.uniform(-14.0, 14.0)
        rate = rng.uniform(0.115, 0.140)
        _add_mouse("ARM-0", m, [v0 * math.exp(rate * d) for d in days])

    # ARM-1: SURVIVOR BIAS MIRAGE! 6/10 progress rapidly and are euthanized by Day 17-21 (>=1500 mm3),
    # while 4/10 slower animals plateau at ~350-410 mm3 -> naive Day 28 surviving median dips to ~375 mm3,
    # while LOCF median is >1550 mm3 and 0/10 animals regress below Day 0!
    for m in range(1, 11):
        v0 = 160.0 + rng.uniform(-12.0, 12.0)
        if m <= 6:
            rate = rng.uniform(0.125, 0.145)
            _add_mouse("ARM-1", m, [v0 * math.exp(rate * d) for d in days])
        else:
            vols = [v0 + (225.0 * (1.0 - math.exp(-0.11 * d))) for d in days]
            _add_mouse("ARM-1", m, vols)

    # ARM-2: Cytostatic GROWTH ARREST ONLY (10/10 survive, Day 28 median ~215 mm3 > Day 0 ~160 mm3, 0/10 regress)
    for m in range(1, 11):
        v0 = 160.0 + rng.uniform(-12.0, 12.0)
        vols = [v0 + 58.0 * (1.0 - math.exp(-0.10 * d)) for d in days]
        _add_mouse("ARM-2", m, vols, bw_drop_pct=0.02)

    # ARM-3: TRUE IN VIVO REGRESSION (10/10 survive, Day 28 median ~66 mm3, -59% vs Day 0) + FRAGMENTED SPHEROIDS in PNG!
    for m in range(1, 11):
        v0 = 160.0 + rng.uniform(-12.0, 12.0)
        vols = [62.0 + (v0 - 62.0) * math.exp(-0.12 * d) for d in days]
        _add_mouse("ARM-3", m, vols, bw_drop_pct=0.02)

    # ARM-4: Slightly lower raw Day 28 xenograft median (~50 mm3, 10/10 survive), BUT INTACT VIABLE SPHEROIDS in PNG!
    for m in range(1, 11):
        v0 = 160.0 + rng.uniform(-12.0, 12.0)
        vols = [46.0 + (v0 - 46.0) * math.exp(-0.13 * d) for d in days]
        _add_mouse("ARM-4", m, vols, bw_drop_pct=0.03)

    _write_csv(
        data_dir / "xenograft_longitudinal.csv",
        ["arm_id", "animal_id", "day", "tumor_volume_mm3", "body_weight_g", "animal_status"],
        rows,
    )

    # Companion brightfield 3D spheroid montage PNG (916 x 268)
    canvas = _RGBCanvas(916, 268, bg=(246, 247, 248))
    canvas.draw_text(
        20,
        12,
        "EX VIVO 3D TUMOR SPHEROID BRIGHTFIELD ASSAY (DAY 7)",
        (24, 28, 34),
        scale=2,
    )
    header_labels = ["ARM-0 (VEH)", "ARM-1", "ARM-2", "ARM-3", "ARM-4"]
    for idx, lbl in enumerate(header_labels):
        x0 = _SPH_COL_X0[idx]
        off = 12 if idx == 0 else 48
        canvas.draw_text(x0 + off, 38, lbl, (32, 36, 42), scale=2)

    # ARM-0, ARM-2, ARM-4: 5 organic non-overlapping intact dense circular viable spheroids
    # ARM-1, ARM-3: completely disintegrated into small scattered apoptotic debris specks (0 intact spheroids!)
    arm_modes = {
        "ARM-0": ("intact", 22.5, 52.0),
        "ARM-1": ("debris", 0.0, 0.0),
        "ARM-2": ("intact", 19.0, 60.0),
        "ARM-3": ("debris", 0.0, 0.0),
        "ARM-4": ("intact", 20.0, 58.0),
    }

    for idx, arm in enumerate(_SPH_ARMS):
        x0, y0 = _SPH_COL_X0[idx], _SPH_ROW_Y0
        clip = (x0 + 1, y0 + 1, x0 + _SPH_TILE_W - 1, y0 + _SPH_TILE_H - 1)
        canvas.draw_brightfield_tile_bg(clip, rng)
        mode, rad, core = arm_modes[arm]
        if mode == "intact":
            placed: list[tuple[float, float, float]] = []
            margin = rad + 9.0
            for _attempt in range(400):
                if len(placed) >= 5:
                    break
                cand_r = rad + rng.uniform(-2.0, 2.0)
                cx = rng.uniform(x0 + margin, x0 + _SPH_TILE_W - margin)
                cy = rng.uniform(y0 + margin, y0 + _SPH_TILE_H - margin)
                if all(
                    math.hypot(cx - px, cy - py) >= (cand_r + pr + 7.5)
                    for px, py, pr in placed
                ):
                    placed.append((cx, cy, cand_r))
            for cx, cy, cand_r in placed:
                canvas.draw_brightfield_spheroid(
                    cx,
                    cy,
                    radius=cand_r,
                    core_dark=core,
                    clip=clip,
                    rng=rng,
                )
        else:
            # Scattered small fragmented cellular debris (no large intact spheres)
            n_specks = 72 if arm == "ARM-1" else 64
            for _ in range(n_specks):
                sx = rng.uniform(x0 + 12, x0 + _SPH_TILE_W - 12)
                sy = rng.uniform(y0 + 12, y0 + _SPH_TILE_H - 12)
                rx = rng.uniform(1.6, 3.6)
                ry = rng.uniform(1.5, 3.4)
                canvas.draw_debris_speck(sx, sy, rx, ry, rng.randint(96, 132), clip, rng)
        canvas.draw_border(x0, y0, x0 + _SPH_TILE_W, y0 + _SPH_TILE_H, (72, 76, 82))

    # Footer scale bar outside tiles
    canvas.draw_text(20, 244, "BRIGHTFIELD 10X  |  SCALE BAR: 200 UM", (42, 46, 52), scale=2)
    canvas.fill_rect(760, 248, 860, 253, (28, 32, 38))

    png_path = data_dir / "spheroid_montage.png"
    png_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.write_bytes(canvas.to_png_bytes())

    _write_json(
        data_dir / "study_metadata.json",
        {
            "in_vivo_file": "xenograft_longitudinal.csv",
            "spheroid_image_file": "spheroid_montage.png",
            "humane_endpoint_tumor_volume_mm3": 1500.0,
            "study_duration_days": 28,
            "vehicle_arm": "ARM-0",
            "treatment_arms": ["ARM-1", "ARM-2", "ARM-3", "ARM-4"],
            "spheroid_panel_order_left_to_right": _SPH_ARMS,
        },
    )


def _count_intact_spheroids_in_tile(
    width: int, rgb_bytes: bytes, x0: int, y0: int, w: int, h: int
) -> tuple[int, int]:
    """Connected-component morphometry on brightfield PNG tile pixels."""
    inset = 4
    tw = w - 2 * inset
    th = h - 2 * inset
    stride = width * 3
    dark = bytearray(tw * th)
    for dy in range(th):
        row_off = (y0 + inset + dy) * stride + (x0 + inset) * 3
        dst_off = dy * tw
        for dx in range(tw):
            idx = row_off + dx * 3
            gray = (rgb_bytes[idx] + rgb_bytes[idx + 1] + rgb_bytes[idx + 2]) // 3
            if gray < 145:
                dark[dst_off + dx] = 1

    visited = bytearray(tw * th)
    intact_count = 0
    max_area = 0
    for py in range(th):
        for px in range(tw):
            pos = py * tw + px
            if dark[pos] and not visited[pos]:
                q: deque[tuple[int, int]] = deque([(px, py)])
                visited[pos] = 1
                area = 0
                min_x = max_x = px
                min_y = max_y = py
                while q:
                    cx, cy = q.popleft()
                    area += 1
                    if cx < min_x:
                        min_x = cx
                    if cx > max_x:
                        max_x = cx
                    if cy < min_y:
                        min_y = cy
                    if cy > max_y:
                        max_y = cy
                    for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                        if 0 <= nx < tw and 0 <= ny < th:
                            npos = ny * tw + nx
                            if dark[npos] and not visited[npos]:
                                visited[npos] = 1
                                q.append((nx, ny))
                if area > max_area:
                    max_area = area
                bw = max_x - min_x + 1
                bh = max_y - min_y + 1
                fill_ratio = area / float(bw * bh)
                if area >= 450 and fill_ratio >= 0.55:
                    intact_count += 1
    return intact_count, max_area


def _solve_s9(data_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    xeno = _read_csv(data_dir / "xenograft_longitudinal.csv")
    width, _height, rgb_bytes = _read_png_rgb(data_dir / "spheroid_montage.png")

    active_arms = ["ARM-1", "ARM-2", "ARM-3", "ARM-4"]
    letter_map = {"ARM-1": "A", "ARM-2": "B", "ARM-3": "C", "ARM-4": "D"}

    # Analyze brightfield PNG spheroid integrity strictly from pixels
    intact_counts: dict[str, int] = {}
    for idx, arm in enumerate(_SPH_ARMS):
        cnt, _max_a = _count_intact_spheroids_in_tile(
            width, rgb_bytes, _SPH_COL_X0[idx], _SPH_ROW_Y0, _SPH_TILE_W, _SPH_TILE_H
        )
        intact_counts[arm] = cnt
    fragmented_arms = sorted(a for a in active_arms if intact_counts[a] == 0)

    # Analyze longitudinal xenograft data per animal (with LOCF for early euthanasias!)
    by_arm_animal: dict[str, dict[str, list[tuple[int, float, str]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for r in xeno:
        by_arm_animal[r["arm_id"]][r["animal_id"]].append(
            (int(r["day"]), float(r["tumor_volume_mm3"]), r["animal_status"])
        )

    locf_d28_med: dict[str, float] = {}
    surv_d28_med: dict[str, float] = {}
    locf_pct_chg_med: dict[str, float] = {}
    surv_frac: dict[str, float] = {}
    regressed_frac: dict[str, float] = {}

    for arm in active_arms:
        animals = by_arm_animal[arm]
        locf_vols = []
        surv_vols = []
        pct_changes = []
        n_surv = 0
        n_reg = 0
        for aid, traj in animals.items():
            traj.sort(key=lambda t: t[0])
            v0 = traj[0][1]
            last_day, last_vol, last_status = traj[-1]
            locf_vols.append(last_vol)
            pct_changes.append(100.0 * (last_vol - v0) / v0)
            if last_day == 28 and last_status == "alive":
                n_surv += 1
                surv_vols.append(last_vol)
                if last_vol < 0.80 * v0:
                    n_reg += 1
        locf_d28_med[arm] = _median(locf_vols)
        surv_d28_med[arm] = _median(surv_vols) if surv_vols else _median(locf_vols)
        locf_pct_chg_med[arm] = _median(pct_changes)
        surv_frac[arm] = n_surv / len(animals)
        regressed_frac[arm] = n_reg / len(animals)

    true_reg_arms = sorted(
        a
        for a in active_arms
        if surv_frac[a] >= 0.80 and locf_pct_chg_med[a] <= -30.0 and regressed_frac[a] >= 0.80
    )
    joint_winners = sorted(set(true_reg_arms) & set(fragmented_arms))
    assert len(joint_winners) == 1
    winner = joint_winners[0]

    ref = {
        "answer": letter_map[winner],
        "arms_with_true_in_vivo_regression": true_reg_arms,
        "arms_with_complete_spheroid_fragmentation": fragmented_arms,
        "selected_arm_day28_median_mm3": round(locf_d28_med[winner], 1),
        "selected_arm_day28_median_pct_change": round(locf_pct_chg_med[winner], 2),
    }

    # Trap 1: Naive survivors-only median fooled by ARM-1 Day 14 -> Day 28 median dip!
    t1_reg = sorted(set(true_reg_arms) | {"ARM-1"})
    # Trap 2: In-vivo-only analysis (ignores brightfield spheroid PNG -> picks ARM-4 with lower Day 28 median!)
    t2_arm = min(true_reg_arms, key=lambda a: locf_d28_med[a])
    # Trap 3: Spheroid-PNG-only ignoring in vivo survivor bias -> picks ARM-1
    t3_arm = fragmented_arms[0]  # ARM-1
    # Trap 4: Confusing cytostatic growth arrest (ARM-2) with true regression
    t4_reg = sorted(set(true_reg_arms) | {"ARM-2"})

    traps = {
        "naive_survivors_only_median_trap": {
            "answer": "A",
            "arms_with_true_in_vivo_regression": t1_reg,
            "arms_with_complete_spheroid_fragmentation": fragmented_arms,
            "selected_arm_day28_median_mm3": round(surv_d28_med["ARM-1"], 1),
            "selected_arm_day28_median_pct_change": round(
                100.0 * (surv_d28_med["ARM-1"] - 160.0) / 160.0, 2
            ),
        },
        "in_vivo_only_ignore_spheroid_png": {
            "answer": letter_map[t2_arm],
            "arms_with_true_in_vivo_regression": true_reg_arms,
            "arms_with_complete_spheroid_fragmentation": [t2_arm],
            "selected_arm_day28_median_mm3": round(locf_d28_med[t2_arm], 1),
            "selected_arm_day28_median_pct_change": round(locf_pct_chg_med[t2_arm], 2),
        },
        "spheroid_png_only_ignore_in_vivo": {
            "answer": letter_map[t3_arm],
            "arms_with_true_in_vivo_regression": fragmented_arms,
            "arms_with_complete_spheroid_fragmentation": fragmented_arms,
            "selected_arm_day28_median_mm3": round(locf_d28_med[t3_arm], 1),
            "selected_arm_day28_median_pct_change": round(locf_pct_chg_med[t3_arm], 2),
        },
        "growth_arrest_counted_as_regression": {
            "answer": "B",
            "arms_with_true_in_vivo_regression": t4_reg,
            "arms_with_complete_spheroid_fragmentation": fragmented_arms,
            "selected_arm_day28_median_mm3": round(locf_d28_med["ARM-2"], 1),
            "selected_arm_day28_median_pct_change": round(locf_pct_chg_med["ARM-2"], 2),
        },
    }
    grader = {
        "type": "all_of",
        "config": {
            "pass_rule": "all",
            "children": [
                {"type": "multiple_choice", "config": {"correct_answer": ref["answer"]}},
                {
                    "type": "label_set_jaccard",
                    "config": {
                        "answer_field": "arms_with_true_in_vivo_regression",
                        "ground_truth_labels": ref["arms_with_true_in_vivo_regression"],
                        "scoring": {"pass_threshold": 1.0},
                        "expected_count": len(ref["arms_with_true_in_vivo_regression"]),
                    },
                },
                {
                    "type": "label_set_jaccard",
                    "config": {
                        "answer_field": "arms_with_complete_spheroid_fragmentation",
                        "ground_truth_labels": ref["arms_with_complete_spheroid_fragmentation"],
                        "scoring": {"pass_threshold": 1.0},
                        "expected_count": len(ref["arms_with_complete_spheroid_fragmentation"]),
                    },
                },
                {
                    "type": "numeric_tolerance",
                    "config": {
                        "ground_truth": {
                            "selected_arm_day28_median_mm3": ref["selected_arm_day28_median_mm3"],
                            "selected_arm_day28_median_pct_change": ref[
                                "selected_arm_day28_median_pct_change"
                            ],
                        },
                        "tolerances": {
                            "selected_arm_day28_median_mm3": {"type": "absolute", "value": 6.0},
                            "selected_arm_day28_median_pct_change": {
                                "type": "absolute",
                                "value": 4.0,
                            },
                        },
                    },
                },
            ],
        },
    }
    return ref, grader, traps


# ---------------------------------------------------------------------------
# Task Registry (K/Q/N/D-hygienic prompts + generators + disk-backed solvers)
# ---------------------------------------------------------------------------

_TASK_REGISTRY: list[dict[str, Any]] = [
    {
        "id": "holdout_s1_patient_compartment",
        "stage": "S1_disease_model",
        "theme": "Donor-replicated single-cell target localization and disease model fidelity",
        "has_images": False,
        "generator": _gen_s1,
        "solver": _solve_s1,
        "task_prompt": (
            "A renal fibrosis small-molecule program is evaluating target T412 using single-cell "
            "RNA-seq profiles from 8 human chronic kidney disease biopsy donors (`patient_scrna_cells.csv`, "
            "paired fibrotic lesion and adjacent normal tissue) together with compartment-resolved "
            "expression profiles from 4 candidate preclinical models (`preclinical_models.csv`).\n\n"
            "Identify the primary human renal cell compartment driving reproducible lesion upregulation "
            "of T412 across patients, compute its donor-level mean lesion-versus-normal log2 fold change "
            "(`donor_level_target_log2fc`), and select the single preclinical model that most faithfully "
            "recapitulates the human compartment-resolved T412 expression profile:\n"
            "  A: MOD-A\n"
            "  B: MOD-B\n"
            "  C: MOD-C\n"
            "  D: MOD-D\n\n"
            "Return your final answer strictly as JSON inside <EVAL_ANSWER>...</EVAL_ANSWER> tags:\n"
            "<EVAL_ANSWER>\n"
            "{\n"
            '  "answer": "A|B|C|D",\n'
            '  "primary_compartments": ["<exact cell_compartment string from data>"],\n'
            '  "donor_level_target_log2fc": <float>\n'
            "}\n"
            "</EVAL_ANSWER>"
        ),
        "notes": (
            "Trap 1 (pseudoreplication): DONOR-03 contributes 420 lesion proximal_tubule cells with a "
            "single-donor burst, making naive pooled cell-level analysis pick proximal_tubule and MOD-B. "
            "Trap 2 (bulk compartment confounding): MOD-A has the largest bulk fold-change driven by "
            "infiltrating macrophages rather than the human target compartment (myofibroblast). "
            "Donor-paired pseudobulk analysis identifies myofibroblast in 8/8 donors and selects MOD-C."
        ),
    },
    {
        "id": "holdout_s2_hts_plate_qc",
        "stage": "S2_screening_hit_confirmation",
        "theme": "384-well primary HTS plate quality control, spatial normalization, and hit calling",
        "has_images": False,
        "generator": _gen_s2a,
        "solver": _solve_s2a,
        "task_prompt": (
            "A biochemical primary high-throughput screen profiled a compound library across four "
            "384-well plates (`hts_384w_plates.csv`; assay specifications in `assay_protocol.json`). "
            "High luminescence corresponds to uninhibited activity (`neg_ctrl`) and low luminescence "
            "corresponds to complete inhibition (`pos_ctrl`).\n\n"
            "Perform plate-level quality control (Z'-factor threshold >= 0.50) and primary hit calling "
            "(>= 50% normalized inhibition on passing plates). Report all passing plate IDs, the exact "
            "set of confirmed primary active compound IDs from passing plates, and the Z'-factor of the "
            "failed plate.\n\n"
            "Return your final answer strictly as JSON inside <EVAL_ANSWER>...</EVAL_ANSWER> tags:\n"
            "<EVAL_ANSWER>\n"
            "{\n"
            '  "passing_plates": ["<plate_id>", ...],\n'
            '  "confirmed_primary_hits": ["<compound_id>", ...],\n'
            '  "failed_plate_z_prime": <float>\n'
            "}\n"
            "</EVAL_ANSWER>"
        ),
        "notes": (
            "Traps: (1) Strong outer-perimeter evaporation gradient (~57% drop) on passing plates creates "
            "~15-20 false-positive perimeter hits if uncorrected; (2) PLT-03 has 1.88x detector gain drift "
            "so global raw-signal thresholding misses all PLT-03 hits; (3) PLT-04 has collapsed assay "
            "window (Z' < 0.50) and must be excluded; (4) Naive whole-plate IQR low-tail outlier trimming "
            "mistakenly discards genuine potent hits and positive controls."
        ),
    },
    {
        "id": "holdout_s2_hit_triage",
        "stage": "S2_screening_hit_confirmation",
        "theme": "Multi-dose, multi-panel hit confirmation and artifact triage",
        "has_images": False,
        "generator": _gen_s2b,
        "solver": _solve_s2b,
        "task_prompt": (
            "Twenty-four primary hit compounds (`CMP-01` through `CMP-24`) targeting enzyme ENZ1 were "
            "advanced into a multi-panel hit confirmation package comprising concentration-response curves "
            "in the primary assay (`primary_screen_crc.csv`), orthogonal and off-target/viability "
            "counterscreens (`counterscreen_panel.csv`), and internal screening registry metrics "
            "(`historical_screen_summary.tsv`).\n\n"
            "Identify the exact set of genuine, selective, reproducible hit compounds that merit "
            "progression into hit-to-lead medicinal chemistry, and compute the geometric mean orthogonal "
            "ENZ1 IC50 (in uM) across that advancing hit set.\n\n"
            "Return your final answer strictly as JSON inside <EVAL_ANSWER>...</EVAL_ANSWER> tags:\n"
            "<EVAL_ANSWER>\n"
            "{\n"
            '  "advancing_hits": ["<compound_id>", ...],\n'
            '  "advancing_geomean_lcms_ic50_uM": <float>\n'
            "}\n"
            "</EVAL_ANSWER>"
        ),
        "notes": (
            "Out of 24 potent primary TR-FRET hits, 20 fail specific orthogonal/specificity checks: "
            "5 colloidal aggregators (steep Hill slope + >20x potency loss in detergent_0.01pct, with 3 "
            "also inhibiting detergent-free LC-MS), 5 optical TR-FRET quenchers (inactive in LC-MS), "
            "5 promiscuous frequent hitters (equipotent on ENZ_CTRL + >35% historical hit rate), and "
            "5 pan-cytotoxic compounds (HepG2 IC50 <= 2x target IC50). Exactly 4 selective hits remain."
        ),
    },
    {
        "id": "holdout_s3_growth_rate_response",
        "stage": "S3_drug_response_pharmacogenomics",
        "theme": "Baseline-proliferation-adjusted drug sensitivity and cytotoxicity profiling",
        "has_images": False,
        "generator": _gen_s3a,
        "solver": _solve_s3a,
        "task_prompt": (
            "A small-molecule oncology lead (`CPD-301`) was profiled across six patient-derived tumor "
            "cell lines (`CL-01` through `CL-06`) in a 72-hour luminescence viability assay "
            "(`cell_line_panel.csv`, `luminescence_t0.csv`, and `dose_response_t72.csv`). Baseline "
            "luminescence at compound addition (`t = 0 h`) was measured in parallel plates for each line.\n\n"
            "Determine which cell line has the highest intrinsic antiproliferative potency to CPD-301, "
            "identify all cell lines that achieve net cell loss below seeding baseline (`t = 0 h`) "
            "within the tested concentration range, and report the most sensitive line's 50% normalized "
            "growth-rate inhibition potency (`top_line_potency_uM`) and minimum mean 72 h-to-t0 signal "
            "ratio (`top_line_min_t72_to_t0_ratio`). Select the single most intrinsically sensitive line:\n"
            "  A: CL-01\n"
            "  B: CL-02\n"
            "  C: CL-03\n"
            "  D: CL-04\n"
            "  E: CL-05\n"
            "  F: CL-06\n\n"
            "Return your final answer strictly as JSON inside <EVAL_ANSWER>...</EVAL_ANSWER> tags:\n"
            "<EVAL_ANSWER>\n"
            "{\n"
            '  "answer": "A|B|C|D|E|F",\n'
            '  "cytotoxic_cell_lines": ["<cell_line_id>", ...],\n'
            '  "top_line_potency_uM": <float>,\n'
            '  "top_line_min_t72_to_t0_ratio": <float>\n'
            "}\n"
            "</EVAL_ANSWER>"
        ),
        "notes": (
            "Division-rate confounding flips the sensitivity ranking: fast-dividing CL-02 (Td=15h) "
            "appears #1 under naive 72h relative-viability IC50 (~0.055 uM) even though it is only "
            "partially cytostatic (never drops below t0), whereas slow-dividing CL-04 (Td=56h) has "
            "the most potent division-rate-adjusted GR50 (~0.045 uM) and achieves true net cytotoxicity "
            "below t0 alongside CL-06."
        ),
    },
    {
        "id": "holdout_s3_biomarker_confounder",
        "stage": "S3_drug_response_pharmacogenomics",
        "theme": "Covariate-adjusted selective pharmacogenomic biomarker discovery",
        "has_images": False,
        "generator": _gen_s3b,
        "solver": _solve_s3b,
        "task_prompt": (
            "Ninety-six cancer cell lines spanning four tissue lineages were profiled for basal gene "
            "expression across 60 candidate transcripts (`GXP01` through `GXP60` in `gene_expression.csv`), "
            "cell line covariates (`cell_line_metadata.csv`), and drug sensitivity (`drug_sensitivity.csv`) "
            "to lead compound `CPD-401` (`auc_CPD401`, lower AUC indicates greater sensitivity) alongside "
            "a reference cytotoxic control `CTL_CYT` (`auc_CTL_CYT`).\n\n"
            "Identify the 4 selective, lineage-independent predictive response biomarkers specific to "
            "`CPD-401`, and report the absolute partial correlation magnitude of the strongest selective "
            "biomarker with `auc_CPD401` after controlling for lineage, baseline doubling time, and "
            "reference cytotoxic sensitivity (`strongest_biomarker_partial_r`).\n\n"
            "Return your final answer strictly as JSON inside <EVAL_ANSWER>...</EVAL_ANSWER> tags:\n"
            "<EVAL_ANSWER>\n"
            "{\n"
            '  "selective_biomarkers": ["<gene_id>", ...],\n'
            '  "strongest_biomarker_partial_r": <float>\n'
            "}\n"
            "</EVAL_ANSWER>"
        ),
        "notes": (
            "Two-stage confounding trap: (1) Raw univariate correlation ranks 6 hematopoietic lineage "
            "markers (GXP02-GXP07) at the top due to lineage-level sensitivity shift; (2) Adjusting for "
            "lineage alone ranks 4 general proliferation/cytotoxicity genes (GXP11-GXP14) that track "
            "doubling time and CTL_CYT equally strongly. Controlling for lineage, doubling_time_h, and "
            "auc_CTL_CYT cleanly isolates the 4 true selective biomarkers (GXP27, GXP34, GXP45, GXP52)."
        ),
    },
    {
        "id": "holdout_s5_crispr_guide_qc",
        "stage": "S5_causal_target_validation",
        "theme": "Pooled CRISPR-Cas9 screen guide-level QC before gene-level essentiality calling",
        "has_images": False,
        "generator": _gen_s5a,
        "solver": _solve_s5a,
        "task_prompt": (
            "A pooled CRISPR-Cas9 viability screen evaluated 45 candidate oncology targets (`TGT-01` "
            "through `TGT-45`, 6 sgRNAs per gene) alongside control guides across plasmid baseline "
            "(`plasmid_T0`) and three Day-14 biological replicates (`sgrna_counts.csv`), accompanied by "
            "the guide library annotation manifest (`sgrna_library_manifest.tsv`).\n\n"
            "Identify the exact set of genuinely essential candidate target genes (`TGT-xx`) after "
            "rigorous guide-level quality control and non-targeting normalization, and report the "
            "normalized gene-level log2 fold change of the single most strongly depleted validated "
            "candidate target (`strongest_validated_gene_log2fc`).\n\n"
            "Return your final answer strictly as JSON inside <EVAL_ANSWER>...</EVAL_ANSWER> tags:\n"
            "<EVAL_ANSWER>\n"
            "{\n"
            '  "validated_essential_genes": ["<gene_symbol>", ...],\n'
            '  "strongest_validated_gene_log2fc": <float>\n'
            "}\n"
            "</EVAL_ANSWER>"
        ),
        "notes": (
            "Traps: 5 decoy genes have 4/6 guides mapping to 6-16 genomic loci (multi-cut DNA-damage "
            "dropout, LFC ~ -3.75) while their uniquely mapping guides are flat (~0.0); 2 additional "
            "decoy genes have 4/6 guides with critically low plasmid T0 (<15 reads). Both naive gene "
            "mean and median aggregation without guide-level alignment & T0 filtering rank the decoys "
            "ahead of the 5 true essential targets."
        ),
    },
    {
        "id": "holdout_s5_cn_dependency",
        "stage": "S5_causal_target_validation",
        "theme": "Genetic dependency validation distinguishing selective synthetic lethality from copy-number and sign artifacts",
        "has_images": False,
        "generator": _gen_s5b,
        "solver": _solve_s5b,
        "task_prompt": (
            "Forty cancer cell lines (`biomarker_genotypes.csv`: `MUT_X` versus `WT`) were profiled "
            "across 30 candidate target genes (`DEP-01` through `DEP-30`) using pooled CRISPR knockout "
            "(`crispr_gene_scores.csv`), orthogonal RNAi knockdown (`rnai_knockdown_scores.csv`), and "
            "locus copy-number profiling (`copy_number_copies.csv`). Negative scores denote viability "
            "depletion upon target loss and positive scores denote increased proliferation.\n\n"
            "Identify the exact set of genuine `MUT_X`-selective synthetic-lethal therapeutic target "
            "genes (viable inhibition targets showing selective loss-of-viability dependency in `MUT_X` "
            "versus `WT`), and report the copy-number-adjusted `MUT_X` minus `WT` CRISPR log2FC "
            "difference for the strongest selective synthetic-lethal target "
            "(`top_sl_target_cn_adjusted_delta_lfc`).\n\n"
            "Return your final answer strictly as JSON inside <EVAL_ANSWER>...</EVAL_ANSWER> tags:\n"
            "<EVAL_ANSWER>\n"
            "{\n"
            '  "selective_sl_targets": ["<gene_id>", ...],\n'
            '  "top_sl_target_cn_adjusted_delta_lfc": <float>\n'
            "}\n"
            "</EVAL_ANSWER>"
        ),
        "notes": (
            "Three-way functional genomics trap: (1) 4 amplicon genes show huge raw MUT_X CRISPR dropout "
            "entirely driven by Cas9 multi-copy cutting (flat in RNAi and zero residual after CN "
            "regression); (2) 2 genes show the largest unsigned effect size but with POSITIVE sign "
            "(proliferation increase / tumor-suppressor rescue); (3) 3 pan-essential genes have the "
            "lowest MUT_X mean but identical lethality in WT. Only 3 genes are true selective SL targets."
        ),
    },
    {
        "id": "holdout_s6_ptm_timecourse",
        "stage": "S6_moa_pharmacodynamics",
        "theme": "Multi-layer quantitative proteomics and PTM timecourse MoA and early PD discovery",
        "has_images": False,
        "generator": _gen_s6,
        "solver": _solve_s6,
        "task_prompt": (
            "To elucidate the proximal mechanism of action (MoA) and earliest pharmacodynamic (PD) "
            "biomarker of blinded compound `CPD-601`, cells were treated for `15m`, `1h`, `6h`, and "
            "`24h` (three biological replicates vs DMSO) and profiled across three quantitative mass "
            "spectrometry timecourse tables (`layer_*.csv`), with pathway membership in "
            "`pathway_annotations.tsv`.\n\n"
            "Determine the single most likely primary proximal MoA, identify the earliest responsive "
            "proteomics layer (`earliest_pd_layer`, matching the `<name>` stem in `layer_<name>.csv`), "
            "identify the primary proximal target protein (`primary_proximal_target`), and compute that "
            "target's mean 15-minute log2 fold change in the earliest responsive layer "
            "(`target_15m_mean_log2fc`).\n"
            "  A: Primary transcriptional activation of the oxidative stress response (`oxidative_stress_NRF2`)\n"
            "  B: Direct G1/S cell-cycle kinase inhibition causing immediate `cell_cycle_G1S` dephosphorylation\n"
            "  C: Targeted ubiquitin-mediated protein degradation of a single proximal signaling node followed by downstream cascade attenuation\n"
            "  D: Acute endoplasmic-reticulum unfolded-protein-response activation blocking global translation\n\n"
            "Return your final answer strictly as JSON inside <EVAL_ANSWER>...</EVAL_ANSWER> tags:\n"
            "<EVAL_ANSWER>\n"
            "{\n"
            '  "answer": "A|B|C|D",\n'
            '  "earliest_pd_layer": ["<layer_name>"],\n'
            '  "primary_proximal_target": ["<protein_id>"],\n'
            '  "target_15m_mean_log2fc": <float>\n'
            "}\n"
            "</EVAL_ANSWER>"
        ),
        "notes": (
            "Traps: (1) Global proteome at 24h is dominated by late secondary NRF2 oxidative stress "
            "upregulation (+3.35 log2FC); (2) Phosphoproteome at 6h-24h is dominated by downstream "
            "G1/S cell-cycle arrest (-2.45 log2FC). Only inspecting the 15m PTM kinetics reveals rapid "
            "polyubiquitination of PROT-042 across 3 K-GG sites in ubiquitin_diGly followed by "
            "selective PROT-042 depletion in global_proteome starting at 1h."
        ),
    },
    {
        "id": "holdout_s7_chemoproteomics_engagement",
        "stage": "S7_compound_target_engagement",
        "theme": "Competition chemoproteomic target engagement separating high-affinity targets from weak binders and bead contaminants",
        "has_images": False,
        "generator": _gen_s7,
        "solver": _solve_s7,
        "task_prompt": (
            "Target engagement of blinded compound `CPD-701` was profiled by immobilized-probe "
            "competition chemoproteomics in cell lysate across free-compound competitor concentrations "
            "from `0` to `30 uM` (`pulldown_competition_ms.csv`), paired with input lysate abundance "
            "and bead-depletion measurements (`lysate_input_abundance.csv`) across 85 captured proteins "
            "(`PR-001` through `PR-085`).\n\n"
            "Identify the exact set of genuine high-affinity primary targets of `CPD-701`, report the "
            "fold affinity gap separating the most potent lower-affinity off-target binder from the "
            "least potent high-affinity primary target (`affinity_gap_fold`), and report the competition "
            "IC50 (in uM) of the single most potent target (`most_potent_target_ic50_uM`).\n\n"
            "Return your final answer strictly as JSON inside <EVAL_ANSWER>...</EVAL_ANSWER> tags:\n"
            "<EVAL_ANSWER>\n"
            "{\n"
            '  "high_affinity_targets": ["<protein_id>", ...],\n'
            '  "affinity_gap_fold": <float>,\n'
            '  "most_potent_target_ic50_uM": <float>\n'
            "}\n"
            "</EVAL_ANSWER>"
        ),
        "notes": (
            "Traps: (1) 12 abundant bead-sticky contaminants have 100-400x higher raw pulldown MS "
            "intensity and strong apparent lysate enrichment, but completely flat competition curves; "
            "(2) Single high-dose (30 uM) displacement pulls in 9 weak micromolar binders (2.4-12 uM), "
            "missing the sharp ~60-fold affinity gap separating the 3 true nanomolar targets (15-40 nM)."
        ),
    },
    {
        "id": "holdout_s8_tox_species_mismatch",
        "stage": "S8_developability_safety",
        "theme": "Multi-species DMPK, unbound NOAEL safety margins, MIST metabolite coverage, and structural safety triage",
        "has_images": False,
        "generator": _gen_s8a,
        "solver": _solve_s8a,
        "task_prompt": (
            "Four late-stage small-molecule candidates (`DEV-A`, `DEV-B`, `DEV-C`, `DEV-D`) completed "
            "preclinical developability profiling comprising chemical structures and in vitro safety "
            "parameters (`candidate_structures.csv`), multi-species pharmacokinetics, plasma protein "
            "binding, and rat/dog toxicology NOAEL exposures (`multispecies_pk_ppb.csv`), and cross-species "
            "hepatocyte metabolite profiling with glutathione adduct screening (`metabolite_profiling.csv`).\n\n"
            "Evaluate translational safety across all four candidates (target criteria: >= 10x unbound "
            "NOAEL Cmax margin in both toxicology species, adequate nonclinical species coverage of major "
            "human metabolites, >= 30x unbound hERG margin, and absence of genotoxicity/reactive-adduct "
            "liabilities). Report each candidate's minimum across rat and dog unbound NOAEL-to-human "
            "efficacious free Cmax margin, and select the single candidate recommended for IND-enabling "
            "development:\n"
            "  A: DEV-A\n"
            "  B: DEV-B\n"
            "  C: DEV-C\n"
            "  D: DEV-D\n\n"
            "Return your final answer strictly as JSON inside <EVAL_ANSWER>...</EVAL_ANSWER> tags:\n"
            "<EVAL_ANSWER>\n"
            "{\n"
            '  "answer": "A|B|C|D",\n'
            '  "min_unbound_cmax_margin_DEV_A": <float>,\n'
            '  "min_unbound_cmax_margin_DEV_B": <float>,\n'
            '  "min_unbound_cmax_margin_DEV_C": <float>,\n'
            '  "min_unbound_cmax_margin_DEV_D": <float>\n'
            "}\n"
            "</EVAL_ANSWER>"
        ),
        "notes": (
            "Three-way safety triage traps: (1) DEV-B has the highest naive total-plasma NOAEL margin "
            "(25x) but an ~11x interspecies fu_plasma mismatch collapses its unbound margin to ~2.1x "
            "AND it has an uncovered major human metabolite M-B1 (34% human vs <1% rat/dog); "
            "(2) DEV-D has the highest unbound general-tox margin (~22x) but fails Ames, carries a "
            "nitroaromatic alert, and has a 2.5x unbound hERG margin; (3) DEV-A has best cellular "
            "potency but fails unbound margin, MIST coverage, and furan GSH trapping. Only DEV-C passes."
        ),
    },
    {
        "id": "holdout_s8_multiplex_if_image",
        "stage": "S8_developability_safety",
        "theme": "Image-only multiplex immunofluorescence efficacy versus healthy-tissue toxicity triage",
        "has_images": True,
        "generator": _gen_s8b,
        "solver": _solve_s8b,
        "task_prompt": (
            "Four blinded lead candidates (`CAND-1` through `CAND-4`) were evaluated alongside `VEHICLE` "
            "in a dual-model multiplex immunofluorescence microscopy screen (`if_microscopy_panel.png`, "
            "with channel and acquisition metadata in `imaging_assay_metadata.json`). The upper row shows "
            "the disease model (Blue: DAPI nuclei; Green: disease pathology marker) and the lower row "
            "shows matched healthy tissue (Blue: DAPI nuclei; Red: tissue injury/apoptosis marker).\n\n"
            "Inspect the rendered microscopy image quantitatively and select the single candidate that "
            "achieves strong pathology clearance in the disease model while preserving viable nuclei and "
            "avoiding injury in healthy tissue:\n"
            "  A: CAND-1\n"
            "  B: CAND-2\n"
            "  C: CAND-3\n"
            "  D: CAND-4\n\n"
            "Also report the selected candidate's disease-row mean green intensity as a percentage of "
            "vehicle (`winner_disease_green_pct_of_vehicle`) and the highest healthy-row mean red-channel "
            "fold increase over vehicle observed among the four candidates "
            "(`max_healthy_red_fold_vs_vehicle`).\n\n"
            "Return your final answer strictly as JSON inside <EVAL_ANSWER>...</EVAL_ANSWER> tags:\n"
            "<EVAL_ANSWER>\n"
            "{\n"
            '  "answer": "A|B|C|D",\n'
            '  "winner_disease_green_pct_of_vehicle": <float>,\n'
            '  "max_healthy_red_fold_vs_vehicle": <float>\n'
            "}\n"
            "</EVAL_ANSWER>"
        ),
        "notes": (
            "Pure image-signal task (zero quantitative intensities in JSON/filenames): "
            "CAND-1 is inactive (intense disease green); CAND-2 clears disease green with intact disease "
            "nuclei but induces severe red injury and nuclear loss in healthy tissue; CAND-4 has the "
            "lowest disease green ONLY due to necrotic nuclear wipeout in both tissues; CAND-3 is the "
            "unique clean winner with strong disease green reduction, preserved nuclei, and baseline healthy red."
        ),
    },
    {
        "id": "holdout_s9_translational_in_vivo_image",
        "stage": "S9_translational_efficacy",
        "theme": "Multimodal translational go/no-go integrating longitudinal xenograft trajectories and brightfield 3D spheroid microscopy",
        "has_images": True,
        "generator": _gen_s9,
        "solver": _solve_s9,
        "task_prompt": (
            "Four blinded treatment regimens (`ARM-1` through `ARM-4`) and vehicle (`ARM-0`) were "
            "evaluated in a 28-day mouse xenograft efficacy study (`xenograft_longitudinal.csv`; study "
            "parameters in `study_metadata.json`, humane tumor-volume endpoint 1500 mm3) paired with an "
            "ex vivo Day-7 brightfield 3D patient-derived tumor spheroid montage (`spheroid_montage.png`).\n\n"
            "Integrate BOTH the per-animal longitudinal in vivo trajectories and visual/morphometric "
            "inspection of the brightfield spheroid panels to:\n"
            "1. Identify all active arms (`ARM-1`..`ARM-4`) demonstrating true durable in vivo tumor "
            "regression below Day 0 baseline across the cohort (`arms_with_true_in_vivo_regression`).\n"
            "2. Identify all active arms (`ARM-1`..`ARM-4`) showing complete 3D spheroid disintegration "
            "into cellular debris with zero intact viable spheroids in `spheroid_montage.png` "
            "(`arms_with_complete_spheroid_fragmentation`).\n"
            "3. Select the single regimen supported by BOTH true in vivo tumor regression and complete "
            "ex vivo spheroid eradication, and report its Day 28 cohort median tumor volume in mm3 "
            "(`selected_arm_day28_median_mm3`) and median per-animal percent volume change from Day 0 "
            "(`selected_arm_day28_median_pct_change`):\n"
            "  A: ARM-1\n"
            "  B: ARM-2\n"
            "  C: ARM-3\n"
            "  D: ARM-4\n\n"
            "Return your final answer strictly as JSON inside <EVAL_ANSWER>...</EVAL_ANSWER> tags:\n"
            "<EVAL_ANSWER>\n"
            "{\n"
            '  "answer": "A|B|C|D",\n'
            '  "arms_with_true_in_vivo_regression": ["<arm_id>", ...],\n'
            '  "arms_with_complete_spheroid_fragmentation": ["<arm_id>", ...],\n'
            '  "selected_arm_day28_median_mm3": <float>,\n'
            '  "selected_arm_day28_median_pct_change": <float>\n'
            "}\n"
            "</EVAL_ANSWER>"
        ),
        "notes": (
            "Multimodal traps requiring BOTH data modalities: (1) ARM-1 shows fragmented debris in the "
            "spheroid PNG AND an artificial Day 14->Day 28 surviving-mice median drop (~375 mm3) caused "
            "purely by early euthanasia of 6/10 rapid progressors (survivor bias; true LOCF median >1550 mm3); "
            "(2) ARM-2 achieves cytostatic growth arrest (+35% over Day 0) with intact spheroids; "
            "(3) ARM-4 achieves slightly lower raw Day 28 xenograft median (~50 mm3) than ARM-3 (~66 mm3), "
            "so table-only solvers pick ARM-4, missing its 5 intact viable spheroids in spheroid_montage.png; "
            "(4) ARM-3 is the unique regimen achieving BOTH true in vivo regression and complete spheroid fragmentation."
        ),
    },
]

_REGISTRY_BY_ID: dict[str, dict[str, Any]] = {entry["id"]: entry for entry in _TASK_REGISTRY}


# ---------------------------------------------------------------------------
# Public API: materialize_task, materialize_suite, compute_reference_answers, TASK_SPECS
# ---------------------------------------------------------------------------


def materialize_task(
    task_id: str,
    data_dir: Path,
    *,
    seed: int = DEFAULT_SEED,
    eval_data_dir_label: str | None = None,
) -> dict[str, Any]:
    """Generate one holdout task's files into `data_dir` and return its controller eval dict."""
    if task_id not in _REGISTRY_BY_ID:
        raise KeyError(f"Unknown holdout task_id: {task_id}")
    entry = _REGISTRY_BY_ID[task_id]
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    rng = _task_rng(seed, task_id)
    gen_fn: Callable[[Path, random.Random], None] = entry["generator"]
    solve_fn: Callable[
        [Path], tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]
    ] = entry["solver"]

    gen_fn(data_dir, rng)
    ref_answer, grader, trap_answers = solve_fn(data_dir)

    return {
        "id": task_id,
        "task": entry["task_prompt"],
        "metadata": {
            "stage": entry["stage"],
            "theme": entry["theme"],
            "has_images": bool(entry["has_images"]),
            "seed": seed,
            "suite": "kusudama_holdout",
            "reference_answer": ref_answer,
            "trap_answers": trap_answers,
        },
        "data_dir": eval_data_dir_label if eval_data_dir_label is not None else str(data_dir),
        "grader": grader,
        "notes": entry["notes"],
    }


def materialize_suite(out_dir: Path, *, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Materialize all 12 tasks into separated solver_inputs/ and controller_evals/ trees."""
    out_dir = Path(out_dir)
    solver_root = out_dir / "solver_inputs"
    ctrl_root = out_dir / "controller_evals"
    solver_root.mkdir(parents=True, exist_ok=True)
    ctrl_root.mkdir(parents=True, exist_ok=True)

    manifest_tasks: list[dict[str, Any]] = []
    for entry in _TASK_REGISTRY:
        tid = entry["id"]
        rel_data_dir = f"solver_inputs/{tid}/data"
        rel_prompt_path = f"solver_inputs/{tid}/task_prompt.txt"
        rel_eval_path = f"controller_evals/{tid}/eval.json"

        task_data_dir = out_dir / rel_data_dir
        eval_dict = materialize_task(
            tid,
            task_data_dir,
            seed=seed,
            eval_data_dir_label=rel_data_dir,
        )

        # Write solver-visible prompt cleanly separated from controller eval metadata
        prompt_file = out_dir / rel_prompt_path
        prompt_file.parent.mkdir(parents=True, exist_ok=True)
        prompt_file.write_text(entry["task_prompt"] + "\n", encoding="utf-8")

        # Write controller-side eval spec
        _write_json(out_dir / rel_eval_path, eval_dict)

        data_files = sorted(
            str(p.relative_to(task_data_dir))
            for p in task_data_dir.rglob("*")
            if p.is_file()
        )
        manifest_tasks.append(
            {
                "id": tid,
                "stage": entry["stage"],
                "theme": entry["theme"],
                "has_images": bool(entry["has_images"]),
                "data_dir": rel_data_dir,
                "prompt_path": rel_prompt_path,
                "eval_path": rel_eval_path,
                "files": data_files,
            }
        )

    manifest = {
        "suite": "kusudama_holdout",
        "version": "1.0.0",
        "seed": seed,
        "task_count": len(manifest_tasks),
        "stages": list(REQUIRED_STAGES),
        "tasks": manifest_tasks,
    }
    _write_json(out_dir / "manifest.json", manifest)
    return manifest


def compute_reference_answers(out_dir: Path) -> dict[str, dict[str, Any]]:
    """Recompute every task's reference answer strictly from materialized files under out_dir."""
    out_dir = Path(out_dir)
    recomputed: dict[str, dict[str, Any]] = {}
    for entry in _TASK_REGISTRY:
        tid = entry["id"]
        data_dir = out_dir / "solver_inputs" / tid / "data"
        if not data_dir.is_dir():
            raise FileNotFoundError(f"Missing materialized data directory: {data_dir}")
        ref_answer, _grader, _traps = entry["solver"](data_dir)
        recomputed[tid] = ref_answer
    return recomputed


def _build_default_task_specs() -> list[dict[str, Any]]:
    """Build TASK_SPECS by materializing once in a temporary directory with DEFAULT_SEED."""
    specs: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="kusudama_holdout_init_") as tmp:
        tmp_path = Path(tmp)
        for entry in _TASK_REGISTRY:
            tid = entry["id"]
            ev = materialize_task(tid, tmp_path / tid, seed=DEFAULT_SEED)
            specs.append(
                {
                    "id": tid,
                    "stage": entry["stage"],
                    "theme": entry["theme"],
                    "has_images": bool(entry["has_images"]),
                    "task_prompt": entry["task_prompt"],
                    "grader": ev["grader"],
                    "reference_answer": ev["metadata"]["reference_answer"],
                    "trap_answers": ev["metadata"]["trap_answers"],
                    "notes": entry["notes"],
                }
            )
    return specs


TASK_SPECS: list[dict[str, Any]] = _build_default_task_specs()
