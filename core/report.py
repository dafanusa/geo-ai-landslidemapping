"""Pembuatan laporan PDF minimalis di memori menggunakan fpdf2 dengan font Unicode."""

from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
from fpdf import FPDF
from fpdf.enums import XPos, YPos

from core.config import (
    APP_TITLE,
    DISCLAIMER_TEXT,
    MODEL_FILENAME,
    OTHER_REGION_WARNING,
)
from core.inference import create_heatmap_bytes, create_overlay_image, image_to_png_bytes

# Warna RGB untuk fpdf2 (menyamai palet biru navy aplikasi)
_RGB_ACCENT = (30, 58, 138)       # #1E3A8A
_RGB_TEXT = (15, 23, 42)          # #0F172A
_RGB_MUTED = (71, 85, 105)        # #475569
_RGB_BG_SEC = (239, 244, 251)     # #EFF4FB
_RGB_BORDER = (220, 228, 240)     # #DCE4F0
_RGB_WARN_BG = (254, 249, 231)    # #FEF9E7
_RGB_WARN_BD = (245, 230, 168)    # #F5E6A8
_RGB_WARN_TX = (122, 92, 0)       # #7A5C00
_RGB_DANGER = (229, 72, 77)       # #E5484D


def _get_dejavu_font_paths() -> dict[str, Path]:
    """Temukan berkas TTF DejaVuSans bawaan matplotlib untuk dukungan teks Indonesia penuh."""
    ttf_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    candidates = {
        "": ttf_dir / "DejaVuSans.ttf",
        "B": ttf_dir / "DejaVuSans-Bold.ttf",
        "I": ttf_dir / "DejaVuSans-Oblique.ttf",
    }
    return {style: path for style, path in candidates.items() if path.is_file()}


class _MinimalReportPDF(FPDF):
    """Subkelas FPDF bergaya minimalis dengan header/footer tipis dan font bersih."""

    def __init__(self, doc_title: str, timestamp_str: str) -> None:
        super().__init__(orientation="P", unit="mm", format="A4")
        self.doc_title = doc_title
        self.timestamp_str = timestamp_str
        self.set_margins(16, 16, 16)
        self.set_auto_page_break(auto=True, margin=16)

        font_paths = _get_dejavu_font_paths()
        if "" in font_paths:
            self.font_family_name = "DejaVuSans"
            self.add_font(self.font_family_name, "", str(font_paths[""]))
            if "B" in font_paths:
                self.add_font(self.font_family_name, "B", str(font_paths["B"]))
            if "I" in font_paths:
                self.add_font(self.font_family_name, "I", str(font_paths["I"]))
        else:
            self.font_family_name = "Helvetica"

    def header(self) -> None:
        if self.page_no() > 1:
            self.set_font(self.font_family_name, "", 8)
            self.set_text_color(*_RGB_MUTED)
            self.cell(0, 6, f"{APP_TITLE}  |  {self.timestamp_str}", align="R", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            self.set_draw_color(*_RGB_BORDER)
            self.line(16, self.get_y(), 194, self.get_y())
            self.ln(4)

    def footer(self) -> None:
        self.set_y(-12)
        self.set_font(self.font_family_name, "", 8)
        self.set_text_color(*_RGB_MUTED)
        self.cell(0, 6, f"Halaman {self.page_no()}", align="C")


def _safe_text(text: str, use_unicode: bool) -> str:
    """Pastikan teks aman jika fallback ke font inti Latin-1."""
    if use_unicode:
        return text
    return text.encode("latin-1", "replace").decode("latin-1")


def _draw_header_block(pdf: _MinimalReportPDF, subtitle: str, timestamp_str: str) -> None:
    """Gambar judul laporan, tanggal-waktu, dan garis aksen teal."""
    f = pdf.font_family_name
    uni = f == "DejaVuSans"

    pdf.set_font(f, "B", 17)
    pdf.set_text_color(*_RGB_TEXT)
    pdf.cell(0, 9, _safe_text(APP_TITLE, uni), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_font(f, "", 10)
    pdf.set_text_color(*_RGB_MUTED)
    pdf.cell(0, 5.5, _safe_text(subtitle, uni), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_font(f, "", 8.5)
    pdf.cell(
        0,
        5,
        _safe_text(f"Tanggal cetak: {timestamp_str}  |  Model: {MODEL_FILENAME}", uni),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    pdf.ln(2)
    pdf.set_draw_color(*_RGB_ACCENT)
    pdf.set_line_width(0.7)
    pdf.line(16, pdf.get_y(), 194, pdf.get_y())
    pdf.set_line_width(0.2)
    pdf.ln(5)


def _draw_params_box(
    pdf: _MinimalReportPDF,
    threshold: float,
    px_size: float | None,
    region: str,
    total_images: int,
) -> None:
    """Gambar kotak ringkasan parameter inferensi."""
    f = pdf.font_family_name
    uni = f == "DejaVuSans"
    x0, y0, w, h = 16.0, pdf.get_y(), 178.0, 20.0

    pdf.set_fill_color(*_RGB_BG_SEC)
    pdf.set_draw_color(*_RGB_BORDER)
    pdf.rect(x0, y0, w, h, style="DF")

    px_txt = f"{px_size:.3f} m/piksel" if (px_size is not None and px_size > 0) else "Tidak diisi"
    items = [
        ("Threshold", f"{threshold:.2f}"),
        ("Resolusi Piksel", px_txt),
        ("Wilayah Target", region),
        ("Jumlah Citra", str(total_images)),
    ]

    col_w = w / len(items)
    for idx, (label, val) in enumerate(items):
        cx = x0 + idx * col_w + 4
        pdf.set_xy(cx, y0 + 3.5)
        pdf.set_font(f, "", 7.5)
        pdf.set_text_color(*_RGB_MUTED)
        pdf.cell(col_w - 6, 4, _safe_text(label.upper(), uni))

        pdf.set_xy(cx, y0 + 9.0)
        pdf.set_font(f, "B", 10)
        pdf.set_text_color(*_RGB_TEXT)
        pdf.cell(col_w - 6, 6, _safe_text(val, uni))

    pdf.set_xy(16, y0 + h + 5)


def _draw_disclaimer_box(pdf: _MinimalReportPDF, region: str) -> None:
    """Gambar kotak disclaimer wajib bergaya kuning lembut."""
    f = pdf.font_family_name
    uni = f == "DejaVuSans"
    text = DISCLAIMER_TEXT
    if region == "Wilayah lain":
        text = f"{text}\n{OTHER_REGION_WARNING}"

    # Pastikan muat di halaman saat ini; bila tidak, pindah halaman
    if pdf.get_y() > 245:
        pdf.add_page()

    x0, y0, w = 16.0, pdf.get_y(), 178.0
    pdf.set_font(f, "", 8.5)
    # Hitung tinggi kira-kira dari teks terbungkus
    lines = pdf.multi_cell(w - 8, 4.5, _safe_text(text, uni), dry_run=True, output="LINES")
    box_h = 8 + len(lines) * 4.5 + 3

    pdf.set_fill_color(*_RGB_WARN_BG)
    pdf.set_draw_color(*_RGB_WARN_BD)
    pdf.rect(x0, y0, w, box_h, style="DF")

    pdf.set_xy(x0 + 4, y0 + 3.5)
    pdf.set_font(f, "B", 8.5)
    pdf.set_text_color(*_RGB_WARN_TX)
    pdf.cell(w - 8, 4.5, _safe_text("Peringatan Penggunaan", uni), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_x(x0 + 4)
    pdf.set_font(f, "", 8.2)
    pdf.multi_cell(w - 8, 4.3, _safe_text(text, uni))
    pdf.set_xy(16, y0 + box_h + 4)


def render_static_map_png(
    bounds: tuple[tuple[float, float], tuple[float, float]] | None = None,
    markers: list[dict[str, Any]] | None = None,
    study_gdf: Any = None,
    title: str = "Peta Lokasi Deteksi",
) -> bytes | None:
    """Render peta lokasi statis ke PNG (Bytes) untuk disematkan ke laporan PDF."""
    if bounds is None and not markers:
        return None

    fig, ax = plt.subplots(figsize=(6.8, 3.3), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F7F8FA")

    # Gambar batas wilayah studi bila tersedia dan berada di sekitar lokasi
    if study_gdf is not None and not getattr(study_gdf, "empty", True):
        try:
            study_gdf.boundary.plot(ax=ax, color="#1E3A8A", linewidth=1.1, alpha=0.80, label="Batas Wilayah Studi")
        except Exception:
            pass

    lons: list[float] = []
    lats: list[float] = []

    if bounds is not None:
        (south, west), (north, east) = bounds
        rect = Rectangle(
            (west, south),
            max(east - west, 1e-6),
            max(north - south, 1e-6),
            linewidth=1.8,
            edgecolor="#E5484D",
            facecolor="#E5484D",
            alpha=0.28,
            label="Area Citra Terdeteksi",
        )
        ax.add_patch(rect)
        c_lat = (south + north) / 2.0
        c_lon = (west + east) / 2.0
        ax.scatter([c_lon], [c_lat], color="#E5484D", s=36, zorder=5)
        lons.extend([west, east])
        lats.extend([south, north])

    if markers:
        for idx, m in enumerate(markers):
            lon, lat = float(m["lon"]), float(m["lat"])
            pct = float(m.get("landslide_pct", 0.0))
            color = "#10B981" if pct < 5.0 else ("#F59E0B" if pct < 20.0 else "#E5484D")
            ax.scatter([lon], [lat], color=color, edgecolor="#1F2937", linewidth=0.6, s=48, zorder=5)
            if idx < 15:
                label_short = str(m.get("filename", ""))[:14]
                ax.annotate(label_short, (lon, lat), xytext=(4, 4), textcoords="offset points", fontsize=7, color="#374151")
            lons.append(lon)
            lats.append(lat)

    if lons and lats:
        min_lon, max_lon = min(lons), max(lons)
        min_lat, max_lat = min(lats), max(lats)
        pad_lon = max((max_lon - min_lon) * 0.45, 0.015)
        pad_lat = max((max_lat - min_lat) * 0.45, 0.015)
        ax.set_xlim(min_lon - pad_lon, max_lon + pad_lon)
        ax.set_ylim(min_lat - pad_lat, max_lat + pad_lat)

    ax.set_title(title, fontsize=10, fontweight="bold", color="#1F2937", pad=8)
    ax.set_xlabel("Longitude (°)", fontsize=8, color="#6B7280")
    ax.set_ylabel("Latitude (°)", fontsize=8, color="#6B7280")
    ax.tick_params(labelsize=7.5, colors="#4B5563")
    ax.grid(True, linestyle="--", linewidth=0.5, color="#D1D5DB", alpha=0.8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#E5E7EB")

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="#FFFFFF", edgecolor="#E5E7EB")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.1, facecolor="#FFFFFF")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def _draw_image_panels_block(
    pdf: _MinimalReportPDF,
    filename: str,
    orig_img: Image.Image,
    prob: np.ndarray,
    mask: np.ndarray,
    stats: dict[str, Any],
) -> None:
    """Gambar blok 3 panel (Asli, Overlay, Heatmap) + statistik untuk satu citra."""
    f = pdf.font_family_name
    uni = f == "DejaVuSans"

    # Cek ruang vertikal (~86 mm)
    if pdf.get_y() + 86 > 278:
        pdf.add_page()

    pdf.set_font(f, "B", 10.5)
    pdf.set_text_color(*_RGB_TEXT)
    w_px, h_px = orig_img.size
    pdf.cell(
        0,
        6,
        _safe_text(f"Citra: {filename}  ({w_px} x {h_px} px)", uni),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    overlay_img = create_overlay_image(orig_img, mask)
    orig_bytes = io.BytesIO(image_to_png_bytes(orig_img))
    overlay_bytes = io.BytesIO(image_to_png_bytes(overlay_img))
    heatmap_bytes = io.BytesIO(create_heatmap_bytes(prob, dpi=120))

    y_img = pdf.get_y() + 1
    panel_w = 56.0
    gap = 5.0
    panel_h = 52.0

    # Label kolom panel
    labels = ["Citra Asli", "Overlay Deteksi (45%)", "Heatmap Probabilitas"]
    for idx, lbl in enumerate(labels):
        pdf.set_xy(16 + idx * (panel_w + gap), y_img)
        pdf.set_font(f, "", 8)
        pdf.set_text_color(*_RGB_MUTED)
        pdf.cell(panel_w, 4, _safe_text(lbl, uni), align="C")

    y_pic = y_img + 5
    pdf.image(orig_bytes, x=16, y=y_pic, w=panel_w, h=panel_h, keep_aspect_ratio=True)
    pdf.image(overlay_bytes, x=16 + (panel_w + gap), y=y_pic, w=panel_w, h=panel_h, keep_aspect_ratio=True)
    pdf.image(heatmap_bytes, x=16 + 2 * (panel_w + gap), y=y_pic, w=panel_w, h=panel_h, keep_aspect_ratio=True)

    y_stats = y_pic + panel_h + 3
    pdf.set_xy(16, y_stats)
    pdf.set_fill_color(*_RGB_BG_SEC)
    pdf.set_draw_color(*_RGB_BORDER)
    pdf.rect(16, y_stats, 178, 12, style="DF")

    luas_txt = f"{stats['area_ha']:.2f} ha" if stats.get("area_ha") is not None else "-"
    stat_line = (
        f"Area Longsor: {stats['landslide_pct']:.2f}%   |   "
        f"Piksel Longsor: {stats['landslide_pixels']:,} / {stats['total_pixels']:,}   |   "
        f"Estimasi Luas: {luas_txt}   |   "
        f"Jumlah Blob: {stats['blob_count']}"
    )
    pdf.set_xy(19, y_stats + 3.2)
    pdf.set_font(f, "", 8.5)
    pdf.set_text_color(*_RGB_TEXT)
    pdf.cell(172, 5.5, _safe_text(stat_line, uni))

    pdf.set_xy(16, y_stats + 17)


def _draw_georef_info_box(pdf: _MinimalReportPDF, georef: dict[str, Any]) -> None:
    """Gambar ringkasan status georeferensi, koordinat, CRS, bounds, dan label simulasi pada PDF."""
    f = pdf.font_family_name
    uni = f == "DejaVuSans"
    status = str(georef.get("status", "none"))
    simulasi = bool(georef.get("simulasi", False))
    crs_txt = str(georef.get("crs") or "-")

    lines_txt: list[str] = [f"Status Georeferensi: {status.upper()}  |  CRS: {crs_txt}"]
    if georef.get("center_lat") is not None and georef.get("center_lon") is not None:
        lines_txt.append(
            f"Koordinat Pusat: ({float(georef['center_lat']):.5f}, {float(georef['center_lon']):.5f})"
        )
    if georef.get("bounds_wgs84") is not None:
        bw = georef["bounds_wgs84"]
        lines_txt.append(
            f"Bounds WGS84 (min_lon, min_lat, max_lon, max_lat): "
            f"[{bw[0]:.5f}, {bw[1]:.5f}, {bw[2]:.5f}, {bw[3]:.5f}]"
        )
    if georef.get("keterangan"):
        lines_txt.append(str(georef["keterangan"]))

    full_txt = "\n".join(lines_txt)
    if pdf.get_y() + 28 > 278:
        pdf.add_page()

    x0, y0, w = 16.0, pdf.get_y(), 178.0
    pdf.set_font(f, "", 8.3)
    wrapped = pdf.multi_cell(w - 8, 4.3, _safe_text(full_txt, uni), dry_run=True, output="LINES")
    box_h = 8 + len(wrapped) * 4.3 + 2

    pdf.set_fill_color(*_RGB_BG_SEC)
    pdf.set_draw_color(*_RGB_BORDER)
    pdf.rect(x0, y0, w, box_h, style="DF")

    pdf.set_xy(x0 + 4, y0 + 3)
    pdf.set_font(f, "B", 8.5)
    pdf.set_text_color(*_RGB_ACCENT)
    pdf.cell(w - 8, 4.5, _safe_text("Informasi Georeferensi", uni), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_x(x0 + 4)
    pdf.set_font(f, "", 8.2)
    pdf.set_text_color(*_RGB_TEXT)
    pdf.multi_cell(w - 8, 4.3, _safe_text(full_txt, uni))
    pdf.set_xy(16, y0 + box_h + 4)


def generate_single_report_pdf(
    filename: str,
    orig_img: Image.Image,
    prob: np.ndarray,
    mask: np.ndarray,
    stats: dict[str, Any],
    threshold: float,
    px_size: float | None,
    region: str,
    bounds: tuple[tuple[float, float], tuple[float, float]] | None = None,
    study_gdf: Any = None,
    coord_note: str | None = None,
    georef: dict[str, Any] | None = None,
) -> io.BytesIO:
    """Buat laporan PDF deteksi tunggal di memori (BytesIO)."""
    timestamp_str = datetime.now().strftime("%d %B %Y, %H:%M")
    pdf = _MinimalReportPDF("Laporan Deteksi Tunggal", timestamp_str)
    pdf.add_page()

    _draw_header_block(pdf, "Laporan Hasil Deteksi Tunggal", timestamp_str)
    _draw_params_box(pdf, threshold=threshold, px_size=px_size, region=region, total_images=1)
    if georef is not None:
        _draw_georef_info_box(pdf, georef)
    _draw_image_panels_block(pdf, filename=filename, orig_img=orig_img, prob=prob, mask=mask, stats=stats)

    # Peta statis untuk status georeferenced (bounds) atau exif_gps (titik kamera)
    markers = None
    map_bounds = bounds
    if georef is not None:
        st_georef = georef.get("status")
        if st_georef == "georeferenced" and georef.get("bounds_wgs84"):
            bw = georef["bounds_wgs84"]
            map_bounds = ((bw[1], bw[0]), (bw[3], bw[2]))
        elif st_georef == "exif_gps" and georef.get("center_lat") is not None:
            map_bounds = None
            markers = [
                {
                    "filename": f"{filename} (EXIF)",
                    "lat": float(georef["center_lat"]),
                    "lon": float(georef["center_lon"]),
                    "landslide_pct": stats["landslide_pct"],
                }
            ]
        elif st_georef in ("none", "gcps", "rpc", "invalid"):
            map_bounds = None

    map_png = render_static_map_png(
        bounds=map_bounds,
        markers=markers,
        study_gdf=study_gdf,
        title=f"Peta Lokasi — {filename}",
    )
    if map_png is not None:
        if pdf.get_y() + 80 > 278:
            pdf.add_page()
        f = pdf.font_family_name
        uni = f == "DejaVuSans"
        pdf.set_font(f, "B", 10.5)
        pdf.set_text_color(*_RGB_TEXT)
        pdf.cell(0, 6, _safe_text("Peta Lokasi (Statis)", uni), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.image(io.BytesIO(map_png), x=16, y=pdf.get_y() + 1, w=178)
        pdf.ln(88)
        if coord_note:
            pdf.set_font(f, "I", 8)
            pdf.set_text_color(*_RGB_MUTED)
            pdf.multi_cell(178, 4.2, _safe_text(coord_note, uni))
            pdf.ln(3)

    _draw_disclaimer_box(pdf, region=region)

    out = io.BytesIO(bytes(pdf.output()))
    out.seek(0)
    return out


def generate_batch_report_pdf(
    results: list[dict[str, Any]],
    threshold: float,
    px_size: float | None,
    region: str,
    study_gdf: Any = None,
) -> io.BytesIO:
    """Buat laporan PDF gabungan batch di memori (BytesIO) berisi tabel, rata-rata, peta, dan panel."""
    timestamp_str = datetime.now().strftime("%d %B %Y, %H:%M")
    pdf = _MinimalReportPDF("Laporan Batch Deteksi Longsor", timestamp_str)
    pdf.add_page()
    f = pdf.font_family_name
    uni = f == "DejaVuSans"

    _draw_header_block(pdf, "Laporan Hasil Deteksi Batch", timestamp_str)
    _draw_params_box(pdf, threshold=threshold, px_size=px_size, region=region, total_images=len(results))

    ok_items = [r for r in results if r.get("status") == "Berhasil"]
    fail_count = len(results) - len(ok_items)

    # Ringkasan agregat
    avg_pct = float(np.mean([r["stats"]["landslide_pct"] for r in ok_items])) if ok_items else 0.0
    avg_blobs = float(np.mean([r["stats"]["blob_count"] for r in ok_items])) if ok_items else 0.0
    areas = [r["stats"]["area_ha"] for r in ok_items if r["stats"].get("area_ha") is not None]
    total_ha_txt = f"{sum(areas):.2f} ha" if areas else "-"

    pdf.set_font(f, "B", 11)
    pdf.set_text_color(*_RGB_TEXT)
    pdf.cell(0, 6, _safe_text("Ringkasan Agregat Batch", uni), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_font(f, "", 9)
    pdf.set_text_color(*_RGB_TEXT)
    summary_txt = (
        f"Berhasil diproses: {len(ok_items)} citra  |  Gagal: {fail_count} citra  |  "
        f"Rata-rata % longsor: {avg_pct:.2f}%  |  Rata-rata blob: {avg_blobs:.1f}  |  "
        f"Total estimasi luas: {total_ha_txt}"
    )
    pdf.multi_cell(178, 5, _safe_text(summary_txt, uni))
    pdf.ln(3)

    # Tabel ringkasan seluruh file
    col_widths = [64, 26, 26, 20, 22, 20]
    headers = ["Nama File", "Ukuran", "% Longsor", "Blob", "Luas (ha)", "Status"]

    def _draw_table_header() -> None:
        pdf.set_fill_color(*_RGB_ACCENT)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font(f, "B", 8)
        for cw, hd in zip(col_widths, headers):
            pdf.cell(cw, 7, _safe_text(hd, uni), border=0, fill=True, align="L" if hd == "Nama File" else "C")
        pdf.ln()

    _draw_table_header()

    for idx, item in enumerate(results):
        if pdf.get_y() > 268:
            pdf.add_page()
            _draw_table_header()

        fill = idx % 2 == 1
        pdf.set_fill_color(*(_RGB_BG_SEC if fill else (255, 255, 255)))
        pdf.set_text_color(*_RGB_TEXT)
        pdf.set_font(f, "", 7.8)

        fname = str(item.get("filename", "-"))
        if len(fname) > 33:
            fname = fname[:30] + "..."
        status = str(item.get("status", "-"))
        if item.get("status") == "Berhasil":
            st_dict = item["stats"]
            size_txt = item.get("size_str", "-")
            pct_txt = f"{st_dict['landslide_pct']:.2f}%"
            blob_txt = str(st_dict["blob_count"])
            ha_txt = f"{st_dict['area_ha']:.2f}" if st_dict.get("area_ha") is not None else "-"
        else:
            size_txt, pct_txt, blob_txt, ha_txt = "-", "-", "-", "-"

        row_vals = [fname, size_txt, pct_txt, blob_txt, ha_txt, status]
        for col_i, (cw, val) in enumerate(zip(col_widths, row_vals)):
            align = "L" if col_i == 0 else "C"
            if col_i == 5 and status != "Berhasil":
                pdf.set_text_color(*_RGB_DANGER)
            else:
                pdf.set_text_color(*_RGB_TEXT)
            pdf.cell(cw, 6.2, _safe_text(val, uni), border="B", fill=fill, align=align)
        pdf.ln()

    pdf.ln(5)

    # Peta statis jika ada item batch yang memiliki koordinat
    markers = [item["marker"] for item in ok_items if item.get("marker") is not None]
    if markers:
        map_png = render_static_map_png(markers=markers, study_gdf=study_gdf, title="Peta Lokasi Hasil Batch")
        if map_png is not None:
            if pdf.get_y() + 85 > 278:
                pdf.add_page()
            pdf.set_font(f, "B", 10.5)
            pdf.set_text_color(*_RGB_TEXT)
            pdf.cell(0, 6, _safe_text("Peta Lokasi (Statis)", uni), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.image(io.BytesIO(map_png), x=16, y=pdf.get_y() + 1, w=178)
            pdf.ln(90)

    # Panel detail per citra berhasil
    if ok_items:
        pdf.add_page()
        pdf.set_font(f, "B", 11.5)
        pdf.set_text_color(*_RGB_TEXT)
        pdf.cell(0, 7, _safe_text("Detail Visual Per Citra", uni), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(2)

        for item in ok_items:
            _draw_image_panels_block(
                pdf,
                filename=item["filename"],
                orig_img=item["orig_img"],
                prob=item["prob"],
                mask=item["mask"],
                stats=item["stats"],
            )

    _draw_disclaimer_box(pdf, region=region)

    out = io.BytesIO(bytes(pdf.output()))
    out.seek(0)
    return out
