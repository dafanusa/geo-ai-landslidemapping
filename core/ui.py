"""Komponen antarmuka bersama untuk Geo-AI Landslide Mapping."""

from __future__ import annotations

import html
from base64 import b64encode
from datetime import date
from typing import TYPE_CHECKING, Any

import streamlit as st

if TYPE_CHECKING:
    import plotly.graph_objects as go

from core.config import (
    APP_TITLE,
    BASE_DIR,
    DEVELOPERS,
    DISCLAIMER_TEXT,
    INPUT_GUIDANCE_ITEMS,
    INSTITUTION,
    OTHER_REGION_WARNING,
    PALETTE,
)


def inject_minimal_css() -> None:
    variables = "".join(
        f"--{key.replace('_', '-')}: {value};" for key, value in PALETTE.items()
        if isinstance(value, str)
    )
    st.html(f"<style>:root {{{variables}}}</style>")
    st.html(BASE_DIR / "assets" / "site.css")


def render_section_heading(eyebrow: str, title: str, subtitle: str = "") -> None:
    description = f"<p>{html.escape(subtitle)}</p>" if subtitle else ""
    st.html(
        f'<div class="section-head"><div class="eyebrow">{html.escape(eyebrow)}</div>'
        f'<h2>{html.escape(title)}</h2>{description}</div>'
    )


def render_footer() -> None:
    with st.container(key="site-footer", gap="medium"):
        brand, links, team = st.columns([1.15, 0.85, 1.15], gap="large")
        with brand:
            # Logo statis agar Streamlit tidak menambahkan tombol layar penuh.
            logo = b64encode((BASE_DIR / "assets" / "brand_navbar.svg").read_bytes()).decode("ascii")
            st.html(
                f'<img src="data:image/svg+xml;base64,{logo}" alt="{html.escape(APP_TITLE)}" '
                'width="192" height="48" draggable="false">'
            )
            st.write("Pemetaan area longsor pada citra satelit dan udara dengan U-Net, TensorFlow, dan data elevasi DEMNAS.")
        with links:
            st.html('<div class="footer-title">Navigasi</div>')
            with st.container(gap=None):
                for page in st.session_state["_pages"].values():
                    st.page_link(page)
        with team:
            st.html('<div class="footer-title">Pengembang</div>')
            st.html(
                '<div class="credits">' + "<br>".join(map(html.escape, DEVELOPERS))
                + f'<strong>{html.escape(INSTITUTION)}</strong></div>'
            )
        st.html(
            f'<div class="footer-end"><span>© {date.today().year} {APP_TITLE}</span>'
            '<span>Hasil deteksi bersifat indikatif dan perlu diverifikasi di lapangan.</span></div>'
        )


def render_page_header(title: str, subtitle: str = "", badge: str = "U-Net Segmentasi Longsor") -> None:
    st.html(
        f'<div class="page-intro"><div class="eyebrow">{html.escape(badge)}</div>'
        f'<h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>'
    )


def render_metric_card(label: str, value: str, subtitle: str | None = None) -> None:
    """Render kartu metrik angka besar bergaya navy bersih."""
    sub_html = f"<div class='minimal-metric-sub'>{html.escape(subtitle)}</div>" if subtitle else ""
    st.markdown(
        f"""
        <div class="minimal-metric-card">
            <div class="minimal-metric-label">{html.escape(label)}</div>
            <div class="minimal-metric-value">{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer(include_other_region_warning: bool = False) -> None:
    """Tampilkan kotak peringatan wajib sesuai spesifikasi warna aplikasi."""
    extra = (
        f"<div style='margin-top:8px;padding-top:8px;border-top:1px solid {PALETTE['warning_border']};'>"
        f"<strong>Catatan Wilayah Lain:</strong> {html.escape(OTHER_REGION_WARNING)}</div>"
        if include_other_region_warning
        else ""
    )
    st.markdown(
        f"""
        <div class="minimal-warning-box">
            <div class="minimal-warning-title">Peringatan & Batasan Model</div>
            <div>{html.escape(DISCLAIMER_TEXT)}</div>
            {extra}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_input_guidance() -> None:
    """Tampilkan panduan ringkas syarat input citra yang disarankan."""
    items_html = "".join(f"<li style='margin-bottom:4px;'>{html.escape(item)}</li>" for item in INPUT_GUIDANCE_ITEMS)
    st.markdown(
        f"""
        <div class="minimal-card" style="margin:0.4rem 0 0.75rem 0;">
            <div class="minimal-card-title">Panduan Input Citra</div>
            <ul class="minimal-card-body" style="padding-left:1.2rem;margin:0;">
                {items_html}
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_minimal_plotly_layout(fig: go.Figure, title: str = "", xaxis_title: str = "", yaxis_title: str = "") -> go.Figure:
    """Terapkan tata letak Plotly simple_white dengan palet navy dan emas."""
    fig.update_layout(
        template="simple_white",
        title=dict(text=title, font=dict(size=14, color=str(PALETTE["navy_dark"]))),
        font=dict(family="Inter, sans-serif", size=12, color=str(PALETTE["text_primary"])),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        margin=dict(l=45, r=20, t=54 if title else 20, b=48),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.26,
            xanchor="right",
            x=1.0,
            font=dict(size=11, color=str(PALETTE["text_secondary"])),
        ),
        xaxis=dict(
            title=xaxis_title,
            showgrid=True,
            gridcolor="#E2E8F0",
            linecolor=str(PALETTE["border"]),
        ),
        yaxis=dict(
            title=yaxis_title,
            showgrid=True,
            gridcolor="#E2E8F0",
            linecolor=str(PALETTE["border"]),
        ),
    )
    return fig


_STATUS_BADGE_STYLES: dict[str, tuple[str, str, str, str]] = {
    "georeferenced": ("Bergeoreferensi", "#DCFCE7", "#166534", "#86EFAC"),
    "gcps": ("Perlu pemrosesan", "#FEF9C7", "#854D0E", "#FDE047"),
    "rpc": ("Perlu pemrosesan", "#FEF9C7", "#854D0E", "#FDE047"),
    "exif_gps": ("Hanya titik kamera (EXIF)", "#DBEAFE", "#1E40AF", "#93C5FD"),
    "none": ("Tanpa koordinat", "#F1F5F9", "#475569", "#CBD5E1"),
    "invalid": ("Tidak valid", "#FEE2E2", "#991B1B", "#FCA5A5"),
}


def render_georef_badge_html(status: str, simulasi: bool = False) -> str:
    """Bangun HTML lencana status georeferensi."""
    label, bg, fg, bd = _STATUS_BADGE_STYLES.get(status, _STATUS_BADGE_STYLES["none"])
    return (
        f"<span style='display:inline-block;padding:3px 10px;border-radius:999px;"
        f"font-size:0.74rem;font-weight:600;background:{bg};color:{fg};border:1px solid {bd};'>"
        f"{html.escape(label)}</span>"
    )


def render_georef_panel(georef: dict[str, Any]) -> None:
    """Tampilkan panel 'Info Georeferensi' dengan lencana status dan detail metadata spasial."""
    status = str(georef.get("status", "none"))
    badges = render_georef_badge_html(status, simulasi=False)
    filename = html.escape(str(georef.get("filename", "-")))
    keterangan = html.escape(str(georef.get("keterangan", "")))

    details: list[str] = []
    if status == "georeferenced":
        crs_txt = html.escape(str(georef.get("crs") or "-"))
        clat = georef.get("center_lat")
        clon = georef.get("center_lon")
        bw = georef.get("bounds_wgs84")
        px_m = georef.get("pixel_size_m")
        area_km2 = georef.get("area_km2")
        in_sa = georef.get("dalam_study_area")
        sa_match = georef.get("study_area_match")
        sa_txt = (
            f"Dalam wilayah studi ({html.escape(str(sa_match or 'Lombok/Palu'))})"
            if in_sa is True
            else ("Di luar wilayah studi Lombok/Palu" if in_sa is False else "Belum diketahui")
        )
        bounds_str = f"[{bw[0]:.5f}, {bw[1]:.5f}, {bw[2]:.5f}, {bw[3]:.5f}]" if bw else "-"
        px_str = f"{px_m:.2f} m/piksel" if px_m is not None else "-"
        km2_str = f"{area_km2:.4f} km²" if area_km2 is not None else "-"
        details.append(
            f"<strong>CRS:</strong> {crs_txt} &nbsp;|&nbsp; "
            f"<strong>Pusat:</strong> ({clat:.5f}, {clon:.5f}) &nbsp;|&nbsp; "
            f"<strong>Resolusi:</strong> {px_str} &nbsp;|&nbsp; "
            f"<strong>Cakupan:</strong> {km2_str}<br>"
            f"<strong>Bounds WGS84 (min_lon, min_lat, max_lon, max_lat):</strong> <code>{bounds_str}</code><br>"
            f"<strong>Status Wilayah Studi:</strong> {sa_txt}"
        )
    elif status == "exif_gps":
        clat = georef.get("center_lat")
        clon = georef.get("center_lon")
        details.append(f"<strong>Titik Kamera (EXIF):</strong> ({clat:.5f}, {clon:.5f})")
    elif status in ("gcps", "rpc"):
        crs_txt = html.escape(str(georef.get("crs") or "-"))
        details.append(f"<strong>CRS Referensi:</strong> {crs_txt}")

    warns = [str(w) for w in (georef.get("peringatan") or []) if w]
    warn_html = ""
    if warns:
        li = "".join(f"<li>{html.escape(w)}</li>" for w in warns)
        warn_html = (
            f"<ul style='margin:6px 0 0 1.1rem;padding:0;color:{PALETTE['warning_text']};"
            f"font-size:0.80rem;'>{li}</ul>"
        )

    detail_html = (
        f"<div style='margin-top:8px;font-size:0.82rem;color:{PALETTE['text_primary']};line-height:1.55;'>"
        f"{'<br>'.join(details)}</div>"
        if details
        else ""
    )

    st.markdown(
        f"""
        <div class="minimal-card" style="margin:0.5rem 0 1rem 0;padding:14px 16px;">
            <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;">
                <div style="font-size:0.90rem;font-weight:600;color:{PALETTE['navy_dark']};">
                    Info Georeferensi — {filename}
                </div>
                <div>{badges}</div>
            </div>
            <div style="margin-top:6px;font-size:0.83rem;color:{PALETTE['text_secondary']};">
                {keterangan}
            </div>
            {detail_html}
            {warn_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
