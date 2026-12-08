"""Opt-in descriptive calculations. This file can be copied into a solver workspace."""

from __future__ import annotations

import math
import random
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Sequence
from numbers import Integral, Real
from pathlib import Path
from statistics import mean, median
from typing import Any


def _num(v: Real) -> float:
    if isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v):
        raise ValueError("expected a finite number")
    return float(v)


def _integer(v: int, minimum: int) -> int:
    if isinstance(v, bool) or not isinstance(v, Integral) or v < minimum:
        raise ValueError(f"expected an integer >= {minimum}")
    return int(v)


def _finish(result: dict, assumptions: list[str], warnings: list[str]) -> dict:
    """Preserve undefined/overflowed statistics as null, never JSON NaN or Infinity."""

    def finite(v: Any, key: str) -> Any:
        if isinstance(v, float) and not math.isfinite(v):
            warnings.append(f"{key}: non-finite result")
            return None
        if isinstance(v, dict):
            return {k: finite(x, str(k)) for k, x in v.items()}
        if isinstance(v, list):
            return [finite(x, key) for x in v]
        return v

    return {**finite(result, ""), "assumptions": assumptions, "warnings": warnings}


def unbound_exposure(
    *,
    total_conc: float,
    total_unit: str,
    fu: float,
    fu_kind: str,
    target_conc: float | None = None,
    target_unit: str | None = None,
) -> dict:
    scales = {"pM": 1e-6, "nM": 0.001, "uM": 1.0, "mM": 1000.0}
    if total_unit not in scales or fu_kind not in ("percent", "fraction"):
        raise ValueError("invalid concentration unit or fu_kind")
    fraction = _num(fu) / (100 if fu_kind == "percent" else 1)
    total_conc = _num(total_conc)
    if not 0 < fraction <= 1 or total_conc < 0:
        raise ValueError("invalid concentration or unbound fraction")
    value = total_conc * fraction * scales[total_unit]
    margin, warnings = None, []
    if target_conc is not None or target_unit is not None:
        target_conc = _num(target_conc)
        if target_unit not in scales or target_conc < 0:
            raise ValueError("target requires a non-negative concentration and a valid unit")
        target = target_conc * scales[target_unit]
        if target:
            margin = value / target
        else:
            warnings.append("margin undefined for zero target")
    return _finish(
        {"unbound_uM": value, "unbound_nM": value * 1000, "margin_vs_target": margin},
        [f"total in {total_unit}; fu in {fu_kind}; target unit: {target_unit}"],
        warnings,
    )


def compare_group_estimators(
    values: Sequence,
    groups: Sequence,
    *,
    group_a: str,
    group_b: str,
    detection_threshold: float,
    replicate_ids: Sequence | None = None,
) -> dict:
    threshold = _num(detection_threshold)
    if (
        group_a == group_b
        or len(values) != len(groups)
        or (replicate_ids is not None and len(values) != len(replicate_ids))
    ):
        raise ValueError("distinct groups and aligned inputs required")
    warnings = []
    pooled = {group_a: [], group_b: []}
    reps = defaultdict(lambda: {group_a: [], group_b: []})
    for i, (value, g) in enumerate(zip(values, groups)):
        if g in pooled:
            pooled[g].append(_num(value))
            if replicate_ids is not None:
                reps[str(replicate_ids[i])][g].append(pooled[g][-1])

    def stats(pair: dict, label: str) -> dict:
        a, b = pair[group_a], pair[group_b]
        if not a or not b:
            raise ValueError("both groups must be present")
        ma, mb = mean(a), mean(b)
        da, db = (sum(v > threshold for v in s) / len(s) for s in (a, b))
        if not db:
            warnings.append(f"{label}: zero detection denominator")
        if min(ma, mb) <= 0:
            warnings.append(f"{label}: log2 mean ratio needs two positive means")
        return {
            "n_a": len(a),
            "n_b": len(b),
            "mean_a": ma,
            "mean_b": mb,
            "mean_diff": ma - mb,
            "median_a": median(a),
            "median_b": median(b),
            "median_diff": median(a) - median(b),
            "detection_frac_a": da,
            "detection_frac_b": db,
            "detection_frac_diff": da - db,
            "detection_ratio": da / db if db else None,
            "log2_mean_ratio": math.log2(ma) - math.log2(mb) if min(ma, mb) > 0 else None,
        }

    result = {"pooled": stats(pooled, "pooled")}
    if replicate_ids is not None:
        table, diffs = [], []
        for rep, pair in reps.items():
            if not all(pair.values()):
                warnings.append(f"{rep}: missing a group; omitted from paired differences")
                table.append(
                    {
                        "replicate": rep,
                        "n_a": len(pair[group_a]),
                        "n_b": len(pair[group_b]),
                        "mean_diff": None,
                    }
                )
                continue
            row = stats(pair, rep)
            diffs.append(row["mean_diff"])
            table.append({"replicate": rep, **row})
        result["per_replicate"] = {
            "per_replicate_table": table,
            **{
                name + "_of_diffs": fn(diffs) if diffs else None
                for name, fn in [("mean", mean), ("median", median), ("min", min), ("max", max)]
            },
        }
    return _finish(
        result,
        [
            f"differences are {group_a} minus {group_b}",
            f"detection is value > {threshold}",
            "replicate differences compare means within the same replicate",
        ],
        warnings,
    )


def partial_correlation_panel(
    x: Sequence, y: Sequence, covariates: Sequence, *, methods: tuple[str, ...]
) -> dict:
    import numpy as np
    import pandas as pd
    from scipy import stats

    if not methods or any(m not in ("pearson", "spearman") for m in methods):
        raise ValueError("request pearson and/or spearman")
    cov = np.asarray(covariates, dtype=object)
    if cov.ndim not in (1, 2) or not cov.size or len(cov) != len(x) or len(y) != len(x):
        raise ValueError("non-empty aligned covariates required")

    def numeric(a: Sequence) -> Any:
        vals = np.asarray(a, dtype=object)
        if any(
            not pd.isna(v) and (isinstance(v, (bool, np.bool_)) or not isinstance(v, Real)) for v in vals.flat
        ):
            raise ValueError("expected numeric observations")
        return np.asarray(np.where(pd.isna(vals), np.nan, vals), dtype=float)

    xy = np.column_stack((numeric(x), numeric(y)))
    if np.ndim(x) != 1 or np.ndim(y) != 1 or xy.shape != (len(x), 2):
        raise ValueError("x and y must be vectors")
    observed = cov[~pd.isna(cov)]
    categorical = cov.ndim == 1 and observed.size and all(isinstance(v, str) for v in observed)
    if categorical:
        mask = ~pd.isna(cov) & np.isfinite(xy).all(axis=1)
        controls = pd.get_dummies(cov[mask], drop_first=True, dtype=float).to_numpy()
    else:
        controls = numeric(cov).reshape(len(x), -1)
        mask = np.isfinite(controls).all(axis=1) & np.isfinite(xy).all(axis=1)
        controls = controls[mask]
    xy, n = xy[mask], int(mask.sum())
    raw, adjusted, warnings = {}, {}, []
    for method in methods:
        raw[method] = {"r": None, "p_value": None}
        adjusted[method] = {"r": None, "p_value": None}
        if n < 2 or np.any(np.ptp(xy, axis=0) == 0):
            warnings.append(f"{method}: constant vector or too few complete observations")
            continue
        coef, p = (stats.pearsonr if method == "pearson" else stats.spearmanr)(*xy.T)
        raw[method] = {"r": float(coef), "p_value": float(p)}
        z, c = xy, controls
        if method == "spearman":
            z = stats.rankdata(xy, axis=0)
            if c.shape[1] and not categorical:
                c = stats.rankdata(c, axis=0)
        design = np.column_stack((np.ones(n), c))
        centered = z - z.mean(axis=0)
        fit, _, rank, _ = np.linalg.lstsq(design, centered, rcond=None)
        residual = centered - design @ fit
        # Relative to each input scale: do not correlate round-off left by an exact fit.
        if np.any(
            np.linalg.norm(residual, axis=0)
            <= np.finfo(float).eps * max(design.shape) * np.linalg.norm(centered, axis=0)
        ):
            warnings.append(f"{method}: constant residual after adjustment")
            continue
        r = float(np.clip(np.corrcoef(residual.T)[0, 1], -1.0, 1.0))
        df = n - int(rank) - 1
        p = None
        if df > 0:
            p = 0.0 if abs(r) == 1 else float(2 * stats.t.sf(abs(r) * math.sqrt(df / (1 - r * r)), df))
        else:
            warnings.append(f"{method}: insufficient residual degrees of freedom for p-value")
        adjusted[method] = {"r": r, "p_value": p}
    return _finish(
        {
            "raw": raw,
            "covariate_adjusted": adjusted,
            "n_total": len(x),
            "n_complete": n,
            "dropped_fraction": 1 - n / len(x),
        },
        [
            "complete cases; OLS with intercept",
            "categorical controls are dummy-coded; partial Spearman uses ranks",
            "adjusted p-values use the two-sided t approximation with residual degrees of freedom",
        ],
        warnings,
    )


def plate_position_excess(
    profiles: Sequence,
    wells: Sequence,
    entities: Sequence,
    *,
    exclude_same_entity: bool,
    n_permutations: int,
    seed: int,
    max_pairs: int,
) -> dict:
    import numpy as np

    _integer(n_permutations, 1)
    _integer(max_pairs, 1)
    if type(exclude_same_entity) is not bool or type(seed) is not int:
        raise ValueError("explicit boolean entity rule and integer seed required")
    matrix = np.asarray(profiles, dtype=object)
    if matrix.ndim != 2 or matrix.shape[1] < 2 or len(matrix) != len(wells) or len(matrix) != len(entities):
        raise ValueError("aligned profiles with at least two features required")
    matrix = np.array([[_num(v) for v in row] for row in matrix])
    keep = np.any(matrix != matrix[:, :1], axis=1)
    matrix = matrix[keep]
    # Scale first to avoid overflow/underflow during centering and normalization.
    matrix /= np.max(np.abs(matrix), axis=1, keepdims=True)
    matrix -= matrix.mean(axis=1, keepdims=True)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    labels = [w for w, k in zip(wells, keep) if k]
    ids = [e for e, k in zip(entities, keep) if k]
    rng = random.Random(seed)

    def sample(labels: list) -> tuple[float | None, int, int]:
        # Order each well by entity. Eligible partners are then contiguous suffixes;
        # sample their flat indices without constructing a quadratic pair table.
        blocks = defaultdict(lambda: defaultdict(list))
        for i, (w, e) in enumerate(zip(labels, ids)):
            blocks[w][e].append(i)
        ordered, starts, ends = [], [], []
        total = skipped = 0
        for block in blocks.values():
            end = len(ordered) + sum(map(len, block.values()))
            for group in block.values():
                next_group = len(ordered) + len(group)
                if exclude_same_entity:
                    skipped += len(group) * (len(group) - 1) // 2
                for i in group:
                    start = next_group if exclude_same_entity else len(ordered) + 1
                    ordered.append(i)
                    starts.append(start)
                    total += end - start
                    ends.append(total)
        n = min(total, max_pairs)
        if not n:
            return None, 0, skipped
        pairs = range(total) if total <= max_pairs else rng.sample(range(total), n)

        def correlation(k: int) -> float:
            i = bisect_right(ends, k)
            j = starts[i] + k - (ends[i - 1] if i else 0)
            return float(matrix[ordered[i]] @ matrix[ordered[j]])

        return mean(map(correlation, pairs)), n, skipped

    obs, n, skipped = sample(labels)
    null = []
    for _ in range(n_permutations):
        rng.shuffle(labels)
        r, _, _ = sample(labels)
        if r is not None:
            null.append(r)
    warnings = [] if exclude_same_entity else ["same-entity pairs included in both observed and null"]
    if obs is None or len(null) < n_permutations:
        warnings.append("no eligible pairs in observed or one or more permuted samples")
    if not all(keep):
        warnings.append("constant profiles omitted")
    avg = mean(null) if null else None
    return _finish(
        {
            "observed_mean_r": obs,
            "null_mean_r": avg,
            "null_std_r": float(np.std(null)) if null else None,
            "excess_r": obs - avg if obs is not None and avg is not None else None,
            "n_pairs_used": n,
            "n_same_entity_pairs_skipped": skipped,
            "n_constant_profiles_skipped": int((~keep).sum()),
            "n_null_used": len(null),
        },
        [
            f"unit-L2 centered profiles; permute wells {n_permutations} times; seed={seed}",
            f"at most {max_pairs} uniform pairs without replacement per draw; population null SD",
        ],
        warnings,
    )


def inspect_smarts_features(smarts_patterns: list[str], smiles_list: list[str] | None = None) -> dict:
    from rdkit import Chem

    result, molecules = {}, []
    if smiles_list is not None:
        molecules = [Chem.MolFromSmiles(s) if isinstance(s, str) and s.strip() else None for s in smiles_list]
        invalid = [i for i, mol in enumerate(molecules) if mol is None]
        result.update(
            n_smiles_total=len(molecules),
            n_smiles_valid=len(molecules) - len(invalid),
            n_smiles_invalid=len(invalid),
            invalid_indices=invalid,
        )
    patterns = []
    warnings = []
    for i, s in enumerate(smarts_patterns):
        query = Chem.MolFromSmarts(s) if isinstance(s, str) and s.strip() else None
        row = {"smarts": s, "valid_smarts": query is not None}
        patterns.append(row)
        if query is None:
            warnings.append(f"pattern {i}: invalid SMARTS")
            continue
        nitrogen = aromatic = amine = protonated = amide = aniline = hydroxyl = False
        for a in query.GetAtoms():
            aromatic |= a.GetIsAromatic()
            hydroxyl |= a.GetAtomicNum() == 8 and a.GetNumExplicitHs() == 1
            if a.GetAtomicNum() != 7:
                continue
            nitrogen = True
            protonated |= a.GetFormalCharge() > 0 and a.GetNumExplicitHs() > 0
            neighbors = list(a.GetNeighbors())
            aryl = any(n.GetIsAromatic() and n.GetAtomicNum() == 6 for n in neighbors)
            acyl = False
            for n in neighbors:
                oxy = sum(
                    b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(n).GetAtomicNum() == 8
                    for b in n.GetBonds()
                )
                acyl |= (n.GetAtomicNum() == 6 and oxy == 1) or (n.GetAtomicNum() == 16 and oxy == 2)
            single = all(b.GetBondType() == Chem.BondType.SINGLE for b in a.GetBonds())
            neutral_n = a.GetFormalCharge() == 0 and not a.GetIsAromatic()
            aniline |= neutral_n and aryl
            amide |= acyl
            description = a.DescribeQuery()
            trivalent = (
                len(neighbors) + a.GetNumExplicitHs() == 3
                or "AtomOr" not in description
                and "AtomTotalDegree 3 = val" in description
            )
            amine |= (
                neutral_n
                and single
                and not aryl
                and not acyl
                and all(n.GetAtomicNum() == 6 for n in neighbors)
                and trivalent
            )
        row.update(
            has_nitrogen=nitrogen,
            has_basic_aliphatic_or_tertiary_amine=amine,
            has_protonated_n=protonated,
            has_aromatic_atom=aromatic,
            has_amide_or_sulfonamide=amide,
            has_aniline_like_n=aniline,
            has_hydroxyl=hydroxyl,
        )
        if smiles_list is not None:
            hits = [i for i, mol in enumerate(molecules) if mol is not None and mol.HasSubstructMatch(query)]
            row.update(match_count=len(hits), matched_indices=hits)
    return _finish(
        {**result, "patterns": patterns},
        [
            "flags describe explicit atoms and bonds in the query graph",
            "amine flag denotes a neutral aliphatic trivalent nitrogen motif, not measured basicity",
            "recursive, wildcard and alternative atom identities do not imply a specific element",
        ],
        warnings,
    )


def _name(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected a non-empty identifier")
    return value


def guide_qc_summary(
    rows: list[dict], *, guide_col: str, gene_col: str, loci_col: str, max_loci: int
) -> dict:
    _integer(max_loci, 1)
    retained, excluded, affected = [], [], set()
    before, after = defaultdict(set), defaultdict(set)
    for i, row in enumerate(rows):
        guide, gene = _name(row[guide_col]), _name(row[gene_col])
        before[gene].add(guide)
        if _integer(row[loci_col], 0) > max_loci:
            excluded.append(i)
            affected.add(gene)
        else:
            retained.append(i)
            after[gene].add(guide)
    return _finish(
        {
            "n_total": len(rows),
            "n_multi_locus": len(excluded),
            "affected_genes": sorted(affected),
            "retained_indices": retained,
            "excluded_indices": excluded,
            "per_gene": {g: {"before": len(before[g]), "after": len(after[g])} for g in before},
        },
        [f"exclude rows with {loci_col} > {max_loci}; per-gene counts use distinct guide identifiers"],
        [],
    )


def longitudinal_subject_summary(
    rows: list[dict], *, subject_col: str, time_col: str, value_col: str, group_col: str, baseline_time: float
) -> dict:
    baseline_time = _num(baseline_time)
    subjects, by_time, groups = defaultdict(dict), defaultdict(list), {}
    times = set()
    for row in rows:
        g, s = _name(row[group_col]), _name(row[subject_col])
        t, v = _num(row[time_col]), _num(row[value_col])
        if t in subjects[g, s]:
            raise ValueError("duplicate observation for group, subject and time")
        subjects[g, s][t] = v
        by_time[g, t].append(v)
        times.add(t)
    summaries, warnings = [], []
    for (g, s), visits in subjects.items():
        group = groups.setdefault(
            g,
            {
                "n_subjects_total": 0,
                "n_final_below_baseline": 0,
                "n_final_above_baseline": 0,
                "n_missing_baseline": 0,
            },
        )
        group["n_subjects_total"] += 1
        t, base = max(visits), visits.get(baseline_time)
        final = visits[t]
        delta = pct = None
        if base is None:
            warnings.append(f"{g}/{s}: missing baseline")
            group["n_missing_baseline"] += 1
        else:
            group["n_final_below_baseline"] += final < base
            group["n_final_above_baseline"] += final > base
            delta = final - base
            if base != 0:
                pct = delta / base * 100
            else:
                warnings.append(f"{g}/{s}: zero baseline; percent change undefined")
        summaries.append(
            {
                "group": g,
                "subject": s,
                "baseline": base,
                "final_time": t,
                "final_value": final,
                "nadir_value": min(visits.values()),
                "delta_final_vs_baseline": delta,
                "pct_change_final_vs_baseline": pct,
            }
        )
    for g, group in groups.items():
        group["active_by_time"] = [
            {
                "time": t,
                "n_active": len(vals),
                "mean": mean(vals) if vals else None,
                "median": median(vals) if vals else None,
            }
            for t in sorted(times)
            for vals in [by_time[g, t]]
        ]
    return _finish(
        {"subjects": summaries, "groups": groups},
        [
            f"baseline is the observed value at {baseline_time}",
            "final means last observed visit; timepoint summaries include only observed subjects",
        ],
        warnings,
    )


def _scaled_gray(image, intensity_range):
    import numpy as np

    if intensity_range is None:
        raise ValueError(f"mode {image.mode} requires an explicit intensity_range")
    lo, hi = map(_num, intensity_range)
    if lo >= hi:
        raise ValueError("intensity_range must be increasing")
    return np.clip((np.asarray(image, dtype=float) - lo) / (hi - lo), 0, 1)


def crop_montage_grid(
    image_path: str | Path,
    *,
    rows: int,
    cols: int,
    out_dir: str | Path,
    margin_frac: float,
    channel_thresholds: dict[str, float] | None = None,
    intensity_range: tuple[float, float] | None = None,
) -> dict:
    import numpy as np
    from PIL import Image

    _integer(rows, 1)
    _integer(cols, 1)
    if not 0 <= _num(margin_frac) < 0.5:
        raise ValueError("margin_frac must be in [0, 0.5)")
    thresholds = {} if channel_thresholds is None else channel_thresholds
    for k, v in thresholds.items():
        if k not in ("R", "G", "B") or not 0 <= _num(v) <= 255:
            raise ValueError("channel thresholds require R/G/B and intensities in [0, 255]")
    with Image.open(image_path) as im:
        if im.mode.startswith(("I", "F")):
            im = Image.fromarray((_scaled_gray(im, intensity_range) * 255).round().astype("uint8"))
        image = im.convert("RGB")
    w, h = image.size
    if rows > h or cols > w:
        raise ValueError("grid cells must contain pixels")
    path = Path(out_dir)
    path.mkdir(exist_ok=True, parents=True)
    panels = []
    for r in range(rows):
        for c in range(cols):
            x, y, xx, yy = c * w // cols, r * h // rows, (c + 1) * w // cols, (r + 1) * h // rows
            dx, dy = int((xx - x) * margin_frac), int((yy - y) * margin_frac)
            box = [x + dx, y + dy, xx - dx, yy - dy]
            crop = image.crop(box)
            name = f"panel_{r}_{c}.png"
            crop.save(path / name)
            pixels = np.asarray(crop).reshape(-1, 3)
            stats = {
                key: dict(zip("RGB", vals.tolist()))
                for key, vals in zip(
                    ("mean", "p50", "p95", "p99"),
                    [pixels.mean(axis=0), *np.percentile(pixels, [50, 95, 99], axis=0)],
                )
            }
            panels.append(
                {
                    "row": r,
                    "col": c,
                    "path": name,
                    "bbox": box,
                    **stats,
                    "fraction_above": {
                        k: float(np.mean(pixels[:, "RGB".index(k)] > v)) for k, v in thresholds.items()
                    },
                }
            )
    return _finish(
        {"panels": panels},
        [
            f"RGB intensities 0..255; strict > thresholds {thresholds}",
            f"half-open pixel boxes; trim floor({margin_frac} * cell dimension) on each edge",
        ],
        [],
    )


def brightfield_component_distribution(
    image_path: str | Path,
    *,
    intensity_threshold: float,
    invert: bool,
    overlay_path: str | Path | None = None,
    intensity_range: tuple[float, float] | None = None,
) -> dict:
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    if not 0 <= _num(intensity_threshold) <= 1 or type(invert) is not bool:
        raise ValueError("threshold must be in [0, 1] and invert must be boolean")
    with Image.open(image_path) as image:
        gray = (
            _scaled_gray(image, intensity_range)
            if image.mode.startswith(("I", "F"))
            else np.asarray(image.convert("L")) / 255.0
        )
    mask = gray < intensity_threshold if invert else gray > intensity_threshold
    labels, n = ndimage.label(mask, structure=np.ones((3, 3)))
    areas = np.bincount(labels.ravel(), minlength=n + 1)[1:]
    components = []
    for i, (y, x) in enumerate(ndimage.find_objects(labels)):
        components.append(
            {
                "area_px": int(areas[i]),
                "area_fraction": float(areas[i] / gray.size),
                "bbox": [x.start, y.start, x.stop, y.stop],
                "aspect_ratio": (x.stop - x.start) / (y.stop - y.start),
            }
        )
    qs = (10, 25, 50, 75, 90, 95)
    quantiles = {f"p{q}": float(np.percentile(areas, q)) if n else None for q in qs}
    edges = np.geomspace(1.0, max(2, int(areas.max()) if n else 2), 11)
    counts, _ = np.histogram(areas, edges)
    if overlay_path is not None:
        overlay = np.repeat((gray * 255).round().astype("uint8")[:, :, None], 3, axis=2)
        if n:
            colors = np.array([[0, 125, 255], [60, 200, 100], [255, 210, 60], [235, 70, 80]])
            quartile = np.searchsorted(np.percentile(areas, [25, 50, 75]), areas)
            overlay[mask] = colors[quartile[labels[mask] - 1]]
        Image.fromarray(overlay).save(overlay_path, format="PNG")
    return _finish(
        {
            "n_components": int(n),
            "components": components,
            "area_quantiles": quantiles,
            "area_histogram": {"edges": edges.tolist(), "counts": counts.tolist()},
        },
        [
            f"8-connected pixels; gray {'<' if invert else '>'} {intensity_threshold}",
            "areas in pixels; boxes have exclusive right and bottom edges; aspect is width/height",
        ],
        [] if n else ["no connected components; area quantiles undefined"],
    )
