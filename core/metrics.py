"""Pembacaan fleksibel CSV metrik evaluasi model dan riwayat pelatihan."""

from __future__ import annotations

from pathlib import Path
import pandas as pd


_METRIC_NAME_HINTS = ("metrik", "metric", "name", "nama", "measure", "indicator")
_VALUE_COL_HINTS = ("nilai", "value", "score", "skor", "val", "result", "hasil")


def _drop_unnamed_index_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Hapus kolom indeks tanpa nama (mis. 'Unnamed: 0') jika hanya berisi urutan baris."""
    cleaned = df.copy()
    cols_to_drop: list[str] = []
    for col in cleaned.columns:
        col_str = str(col).strip()
        if col_str == "" or col_str.lower().startswith("unnamed:"):
            series = cleaned[col]
            numeric_vals = pd.to_numeric(series, errors="coerce")
            # Buang kolom unnamed bila berbentuk angka indeks 0..n-1 atau 1..n atau seluruhnya NaN
            if numeric_vals.isna().all():
                cols_to_drop.append(col)
            elif numeric_vals.notna().all() and len(cleaned.columns) > 2:
                expected_zero = pd.Series(range(len(cleaned)), index=cleaned.index, dtype=float)
                expected_one = pd.Series(range(1, len(cleaned) + 1), index=cleaned.index, dtype=float)
                if (numeric_vals.astype(float) == expected_zero).all() or (
                    numeric_vals.astype(float) == expected_one
                ).all():
                    cols_to_drop.append(col)
    if cols_to_drop:
        cleaned = cleaned.drop(columns=cols_to_drop)
    return cleaned


def load_eval_metrics(path: Path | None) -> pd.DataFrame | None:
    """Baca metrik evaluasi test secara fleksibel menjadi kolom ['Metrik', 'Nilai'].

    Mendukung format panjang (baris per metrik), format lebar (1 baris banyak kolom),
    nama kolom berbeda, serta kolom indeks tanpa nama. Mengembalikan None jika file
    tidak ditemukan atau format tidak dapat diparsing.
    """
    if path is None or not path.is_file():
        return None

    try:
        df = pd.read_csv(path)
    except Exception:
        return None

    if df.empty:
        return None

    df = _drop_unnamed_index_cols(df)
    if df.empty or len(df.columns) == 0:
        return None

    # Format lebar: 1 baris berisi beberapa kolom numerik (mis. Precision, Recall, F1, ...)
    if len(df) == 1 and len(df.columns) >= 2:
        rows: list[dict[str, object]] = []
        for col in df.columns:
            col_name = str(col).strip()
            if col_name.lower().startswith("unnamed:"):
                continue
            val = pd.to_numeric(df.iloc[0][col], errors="coerce")
            if pd.notna(val):
                rows.append({"Metrik": col_name, "Nilai": float(val)})
        if rows:
            return pd.DataFrame(rows)

    # Format panjang: cari kolom nama metrik & kolom nilai numerik secara otomatis
    name_col: str | None = None
    value_col: str | None = None

    # Cek kecocokan kata kunci header terlebih dahulu
    for col in df.columns:
        col_lower = str(col).strip().lower()
        if name_col is None and any(hint in col_lower for hint in _METRIC_NAME_HINTS):
            name_col = str(col)
        if value_col is None and any(hint in col_lower for hint in _VALUE_COL_HINTS):
            numeric_try = pd.to_numeric(df[col], errors="coerce")
            if numeric_try.notna().any():
                value_col = str(col)

    # Jika belum ditemukan lewat header, deteksi dari tipe data kolom
    if name_col is None:
        for col in df.columns:
            if str(col) == value_col:
                continue
            numeric_try = pd.to_numeric(df[col], errors="coerce")
            # Kolom nama metrik dominan bukan angka
            if numeric_try.isna().sum() >= max(1, len(df) // 2):
                name_col = str(col)
                break

    if value_col is None:
        for col in df.columns:
            if str(col) == name_col:
                continue
            numeric_try = pd.to_numeric(df[col], errors="coerce")
            if numeric_try.notna().sum() >= max(1, len(df) // 2):
                value_col = str(col)
                break

    # Fallback jika tepat 2 kolom tersisa
    if (name_col is None or value_col is None) and len(df.columns) >= 2:
        c0, c1 = df.columns[0], df.columns[1]
        v1 = pd.to_numeric(df[c1], errors="coerce")
        v0 = pd.to_numeric(df[c0], errors="coerce")
        if v1.notna().any() and v0.isna().any():
            name_col, value_col = str(c0), str(c1)
        elif v0.notna().any() and v1.isna().any():
            name_col, value_col = str(c1), str(c0)

    if name_col is None or value_col is None:
        return None

    parsed = pd.DataFrame(
        {
            "Metrik": df[name_col].astype(str).str.strip(),
            "Nilai": pd.to_numeric(df[value_col], errors="coerce"),
        }
    )
    parsed = parsed[parsed["Metrik"].ne("") & parsed["Metrik"].ne("nan") & parsed["Nilai"].notna()]
    parsed = parsed.reset_index(drop=True)

    return parsed if not parsed.empty else None


def load_training_history(path: Path | None) -> pd.DataFrame | None:
    """Baca riwayat training CSV dan pastikan memiliki kolom 'epoch' serta metrik numerik."""
    if path is None or not path.is_file():
        return None

    try:
        df = pd.read_csv(path)
    except Exception:
        return None

    if df.empty:
        return None

    df = _drop_unnamed_index_cols(df)

    # Konversi seluruh kolom ke numerik bila memungkinkan
    numeric_cols: list[str] = []
    epoch_col: str | None = None
    for col in list(df.columns):
        col_clean = str(col).strip()
        if col_clean.lower().startswith("unnamed:"):
            df = df.drop(columns=[col])
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        if series.notna().any():
            df[col] = series
            if col_clean.lower() == "epoch":
                epoch_col = col
            else:
                numeric_cols.append(col)

    if not numeric_cols:
        return None

    if epoch_col is None:
        df.insert(0, "epoch", range(len(df)))
    elif epoch_col != "epoch":
        df = df.rename(columns={epoch_col: "epoch"})

    return df.reset_index(drop=True)


def get_metric_pairs(history_df: pd.DataFrame) -> list[tuple[str, str | None, str]]:
    """Kelompokkan kolom riwayat training menjadi pasangan (train_col, val_col, label_rapi)."""
    cols = [c for c in history_df.columns if c != "epoch" and pd.api.types.is_numeric_dtype(history_df[c])]
    col_set = set(cols)
    used: set[str] = set()
    pairs: list[tuple[str, str | None, str]] = []

    # Prioritaskan loss terlebih dahulu
    ordered = (["loss"] if "loss" in col_set else []) + [c for c in cols if c != "loss"]
    for col in ordered:
        if col in used or col.startswith("val_"):
            continue
        val_col = f"val_{col}" if f"val_{col}" in col_set else None
        used.add(col)
        if val_col:
            used.add(val_col)
        label = col.replace("_", " ").strip().title()
        pairs.append((col, val_col, label))

    # Tangani kolom val_* yang berdiri sendiri
    for col in cols:
        if col not in used:
            used.add(col)
            label = col.replace("_", " ").strip().title()
            pairs.append((col, None, label))

    return pairs
