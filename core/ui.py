"""Komponen UI bertema biru navy modern, kartu elevasi bersih, disclaimer, dan helper Plotly."""

from __future__ import annotations

import html
from typing import Any

import plotly.graph_objects as go
import streamlit as st

from core.config import (
    DISCLAIMER_TEXT,
    INPUT_GUIDANCE_ITEMS,
    OTHER_REGION_WARNING,
    PALETTE,
)


def inject_minimal_css() -> None:
    """Terapkan CSS biru navy modern dengan kontras latar, kartu elevasi, dan aksen terstruktur."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"], .stApp {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: {PALETTE["text_primary"]};
            background:
                radial-gradient(circle at 88% 4%, rgba(30, 64, 175, 0.08) 0%, rgba(30, 64, 175, 0) 38%),
                radial-gradient(circle at 10% 18%, rgba(37, 99, 235, 0.06) 0%, rgba(37, 99, 235, 0) 34%),
                linear-gradient(180deg, #EAF0FA 0%, #F4F7FC 260px, #F8FAFC 100%);
            background-attachment: fixed;
        }}

        /* Header Streamlit transparan tanpa bar putih + jarak atas pas */
        header[data-testid="stHeader"],
        header[data-testid="stAppHeader"] {{
            background: transparent !important;
            border-bottom: none !important;
            box-shadow: none !important;
            height: 2.4rem !important;
        }}
        [data-testid="stAppToolbar"] {{
            background: transparent !important;
        }}
        [data-testid="stExpandSidebarButton"] {{
            background-color: rgba(255, 255, 255, 0.90) !important;
            border: 1px solid {PALETTE["border"]} !important;
            border-radius: 8px !important;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.08) !important;
        }}
        .block-container {{
            max-width: 1240px;
            padding-top: 1.45rem !important;
            padding-bottom: 3.2rem;
        }}

        /* Tipografi judul & penanda aksen biru navy pada subjudul konten */
        h1, h2, h3 {{
            font-weight: 600 !important;
            color: {PALETTE["navy_dark"]};
            letter-spacing: -0.015em;
        }}
        .main h2, [data-testid="stMainBlockContainer"] h2 {{
            font-size: 1.22rem !important;
            color: {PALETTE["navy_dark"]} !important;
            margin-top: 1.55rem !important;
            margin-bottom: 0.8rem !important;
            padding-left: 12px;
            border-left: 4px solid {PALETTE["accent"]};
        }}
        .main h3, [data-testid="stMainBlockContainer"] h3 {{
            font-size: 1.04rem !important;
            color: #1E293B !important;
        }}

        /* Sidebar Deep Navy penuh bergaya dashboard modern */
        section[data-testid="stSidebar"] {{
            background:
                radial-gradient(circle at 85% 6%, rgba(59, 130, 246, 0.22) 0%, rgba(59, 130, 246, 0) 42%),
                linear-gradient(180deg, #09112E 0%, #0F1E4A 50%, #172554 100%) !important;
            border-right: 1px solid rgba(147, 197, 253, 0.18) !important;
            box-shadow: 4px 0 20px rgba(9, 17, 46, 0.16);
        }}
        /* Sidebar Header ringkas berlabel brand agar area atas sidebar tidak kosong */
        section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {{
            min-height: 2.6rem !important;
            height: auto !important;
            padding: 0.75rem 1rem 0.55rem 1.05rem !important;
            margin-bottom: 0.15rem !important;
            border-bottom: 1px solid rgba(147, 197, 253, 0.16);
            display: flex !important;
            align-items: center !important;
            justify-content: space-between !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stSidebarHeader"]::before {{
            content: "Geo-AI Landslide Mapping";
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.01em;
            color: #FFFFFF;
            white-space: nowrap;
        }}
        section[data-testid="stSidebar"] [data-testid="stSidebarNav"] {{
            padding-top: 0.45rem !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] svg,
        section[data-testid="stSidebar"] button[kind="header"] svg {{
            fill: #E2E8F0 !important;
            color: #E2E8F0 !important;
        }}
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3 {{
            color: #FFFFFF !important;
        }}
        section[data-testid="stSidebar"] .stMarkdown p,
        section[data-testid="stSidebar"] .stMarkdown li,
        section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
        section[data-testid="stSidebar"] [data-testid="stCheckbox"] label p,
        section[data-testid="stSidebar"] [data-testid="stRadio"] label p,
        section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
        section[data-testid="stSidebar"] .stCaption {{
            color: #E2E8F0 !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stSliderTickBarMin"],
        section[data-testid="stSidebar"] [data-testid="stSliderTickBarMax"],
        section[data-testid="stSidebar"] [data-testid="stSliderThumbValue"] {{
            color: #BFDBFE !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stNavSectionHeader"],
        section[data-testid="stSidebar"] [data-testid="stSidebarNav"] header span {{
            color: #93C5FD !important;
            font-size: 0.72rem !important;
            font-weight: 700 !important;
            letter-spacing: 0.08em !important;
            text-transform: uppercase !important;
        }}
        section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"] {{
            border-radius: 10px;
            margin: 3px 6px;
            padding: 6px 10px;
            color: #E2E8F0 !important;
            transition: background-color 0.15s ease, transform 0.15s ease;
        }}
        section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"] span,
        section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"] p {{
            color: #E2E8F0 !important;
        }}
        section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"] svg {{
            fill: #93C5FD !important;
            color: #93C5FD !important;
        }}
        section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"]:hover {{
            background-color: rgba(255, 255, 255, 0.11) !important;
        }}
        section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"][aria-current="page"] {{
            background: linear-gradient(90deg, rgba(59, 130, 246, 0.36) 0%, rgba(37, 99, 235, 0.18) 100%) !important;
            border-left: 3px solid #60A5FA !important;
            font-weight: 600 !important;
            box-shadow: inset 0 0 0 1px rgba(147, 197, 253, 0.22);
        }}
        section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"][aria-current="page"] span,
        section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"][aria-current="page"] p,
        section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"][aria-current="page"] svg {{
            color: #FFFFFF !important;
            fill: #FFFFFF !important;
        }}
        section[data-testid="stSidebar"] div[data-testid="stExpander"],
        section[data-testid="stSidebar"] div[data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: rgba(15, 23, 42, 0.42) !important;
            border: 1px solid rgba(147, 197, 253, 0.22) !important;
            box-shadow: none !important;
        }}
        section[data-testid="stSidebar"] div[data-testid="stExpander"] summary,
        section[data-testid="stSidebar"] div[data-testid="stExpander"] summary p,
        section[data-testid="stSidebar"] div[data-testid="stExpander"] summary svg {{
            color: #F8FAFC !important;
            fill: #F8FAFC !important;
        }}
        section[data-testid="stSidebar"] input,
        section[data-testid="stSidebar"] div[data-baseweb="select"] > div {{
            background-color: #F8FAFC !important;
            color: #0F172A !important;
            border-color: rgba(147, 197, 253, 0.35) !important;
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {{
            background-color: rgba(255, 255, 255, 0.12) !important;
            border: 1px solid rgba(191, 219, 254, 0.30) !important;
            color: #FFFFFF !important;
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {{
            background-color: rgba(255, 255, 255, 0.22) !important;
            border-color: #93C5FD !important;
            color: #FFFFFF !important;
        }}
        section[data-testid="stSidebar"] hr {{
            border-top: 1px solid rgba(147, 197, 253, 0.22) !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stSidebarNavSeparator"] {{
            border-color: rgba(147, 197, 253, 0.18) !important;
        }}

        /* Hilangkan menu, tombol deploy, dan footer bawaan Streamlit */
        #MainMenu,
        [data-testid="stMainMenu"] {{ display: none !important; }}
        footer {{ visibility: hidden; }}
        .stDeployButton,
        [data-testid="stAppDeployButton"] {{ display: none !important; }}
        [data-testid="stStatusWidget"] {{ visibility: hidden; }}

        /* Header Banner Deep Navy dengan efek sorotan radial halus */
        .navy-hero-header {{
            position: relative;
            overflow: hidden;
            background:
                radial-gradient(circle at 92% 18%, rgba(96, 165, 250, 0.28) 0%, rgba(96, 165, 250, 0) 45%),
                linear-gradient(135deg, #0B1437 0%, #172554 52%, #1E40AF 100%);
            border-radius: 16px;
            padding: 26px 28px;
            margin-bottom: 1.45rem;
            border: 1px solid rgba(147, 197, 253, 0.24);
            box-shadow: 0 10px 26px rgba(15, 23, 42, 0.16);
        }}
        .navy-hero-header h1,
        .navy-hero-header .navy-hero-title,
        .navy-hero-card h1,
        .navy-hero-card .navy-hero-title {{
            color: #FFFFFF !important;
        }}
        .navy-hero-header code,
        .navy-hero-card code,
        .hero-code-chip {{
            background-color: rgba(255, 255, 255, 0.15) !important;
            color: #E0F2FE !important;
            border: 1px solid rgba(191, 219, 254, 0.30) !important;
            padding: 1px 7px !important;
            border-radius: 6px !important;
            font-size: 0.85em !important;
        }}
        .navy-hero-badge {{
            display: inline-block;
            font-size: 0.70rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #DBEAFE;
            background-color: rgba(255, 255, 255, 0.12);
            border: 1px solid rgba(191, 219, 254, 0.30);
            padding: 4px 12px;
            border-radius: 999px;
            margin-bottom: 10px;
        }}
        .navy-hero-title {{
            font-size: 1.85rem;
            font-weight: 700 !important;
            color: #FFFFFF !important;
            line-height: 1.2;
            margin: 0;
        }}
        .navy-hero-sub {{
            font-size: 0.94rem;
            color: #DBEAFE;
            margin-top: 8px;
            margin-bottom: 0;
            line-height: 1.52;
            max-width: 840px;
        }}
        .hero-mini-kpi {{
            background-color: #FFFFFF;
            border: 1px solid {PALETTE["border"]};
            border-top: 3px solid {PALETTE["accent"]};
            border-radius: 10px;
            padding: 10px 12px;
            text-align: center;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }}
        .hero-mini-kpi-val {{
            font-size: 1.02rem;
            font-weight: 700;
            color: {PALETTE["navy_dark"]};
            line-height: 1.25;
        }}
        .hero-mini-kpi-lbl {{
            font-size: 0.72rem;
            color: {PALETTE["text_secondary"]};
            margin-top: 2px;
        }}

        /* Kontainer, expander, tabel, dan frame gambar putih bersih dengan bayangan halus */
        div[data-testid="stVerticalBlockBorderWrapper"],
        div[data-testid="stExpander"] {{
            background-color: {PALETTE["bg_card"]};
            border-radius: 12px !important;
            border: 1px solid {PALETTE["border"]} !important;
            box-shadow: 0 3px 10px rgba(15, 23, 42, 0.05) !important;
        }}
        div[data-testid="stDataFrame"] {{
            background-color: #FFFFFF;
            border-radius: 10px;
            border: 1px solid {PALETTE["border"]};
            padding: 4px;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }}
        div[data-testid="stImage"] img {{
            border-radius: 10px;
            border: 1px solid {PALETTE["border"]};
            box-shadow: 0 3px 10px rgba(15, 23, 42, 0.06);
        }}

        /* Tombol utama biru navy & sekunder putih outline */
        .stButton > button, .stDownloadButton > button {{
            border-radius: 9px !important;
            font-weight: 500 !important;
            transition: all 0.16s ease;
        }}
        .stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {{
            background: linear-gradient(135deg, #1E3A8A 0%, #1D4ED8 100%) !important;
            border: 1px solid #1E3A8A !important;
            color: #FFFFFF !important;
            box-shadow: 0 3px 8px rgba(30, 58, 138, 0.24) !important;
        }}
        .stButton > button[kind="primary"]:hover, .stDownloadButton > button[kind="primary"]:hover {{
            background: linear-gradient(135deg, #172554 0%, #1E3A8A 100%) !important;
            border-color: #172554 !important;
            transform: translateY(-1px);
        }}
        .stButton > button[kind="secondary"], .stDownloadButton > button[kind="secondary"] {{
            background-color: #FFFFFF !important;
            border: 1px solid {PALETTE["border"]} !important;
            color: {PALETTE["navy_dark"]} !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04) !important;
        }}
        .stButton > button[kind="secondary"]:hover, .stDownloadButton > button[kind="secondary"]:hover {{
            background-color: {PALETTE["bg_secondary"]} !important;
            border-color: {PALETTE["accent"]} !important;
            color: {PALETTE["accent"]} !important;
        }}

        /* File uploader bernuansa biru lembut */
        [data-testid="stFileUploaderDropzone"] {{
            background-color: #FFFFFF !important;
            border: 1.5px dashed #60A5FA !important;
            border-radius: 12px !important;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }}
        [data-testid="stFileUploaderDropzone"]:hover {{
            border-color: {PALETTE["accent"]} !important;
            background-color: {PALETTE["bg_secondary"]} !important;
        }}

        /* Kartu metrik putih dengan aksen garis atas gradien navy & hover elevasi */
        .minimal-metric-card {{
            position: relative;
            background-color: {PALETTE["bg_card"]};
            border: 1px solid {PALETTE["border"]};
            border-top: 3px solid {PALETTE["accent"]};
            border-radius: 12px;
            padding: 15px 17px;
            margin-bottom: 0.65rem;
            min-height: 108px;
            box-shadow: 0 3px 10px rgba(15, 23, 42, 0.05);
            transition: transform 0.16s ease, box-shadow 0.16s ease, border-color 0.16s ease;
        }}
        .minimal-metric-card:hover {{
            transform: translateY(-2px);
            border-color: #93C5FD;
            box-shadow: 0 8px 18px rgba(30, 58, 138, 0.10);
        }}
        .minimal-metric-label {{
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {PALETTE["text_secondary"]};
            margin-bottom: 5px;
            line-height: 1.3;
        }}
        .minimal-metric-value {{
            font-size: 1.58rem;
            font-weight: 700;
            color: {PALETTE["navy_dark"]};
            line-height: 1.2;
        }}
        .minimal-metric-sub {{
            font-size: 0.76rem;
            color: {PALETTE["text_secondary"]};
            margin-top: 5px;
        }}

        /* Kartu langkah / info */
        .minimal-card {{
            background-color: {PALETTE["bg_card"]};
            border: 1px solid {PALETTE["border"]};
            border-left: 4px solid {PALETTE["accent"]};
            border-radius: 12px;
            padding: 16px 18px;
            height: 100%;
            box-shadow: 0 3px 10px rgba(15, 23, 42, 0.05);
            transition: transform 0.16s ease, box-shadow 0.16s ease;
        }}
        .minimal-step-card {{
            min-height: 172px;
        }}
        .minimal-step-card:hover {{
            transform: translateY(-2px);
            box-shadow: 0 8px 18px rgba(30, 58, 138, 0.09);
        }}
        .minimal-card-step {{
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 600;
            color: {PALETTE["accent"]};
            background-color: {PALETTE["accent_light"]};
            padding: 3px 10px;
            border-radius: 999px;
            margin-bottom: 8px;
        }}
        .minimal-card-title {{
            font-size: 0.98rem;
            font-weight: 600;
            color: {PALETTE["navy_dark"]};
            margin-bottom: 6px;
        }}
        .minimal-card-body {{
            font-size: 0.86rem;
            color: {PALETTE["text_secondary"]};
            line-height: 1.55;
        }}

        /* Kotak disclaimer wajib */
        .minimal-warning-box {{
            background-color: {PALETTE["warning_bg"]};
            border: 1px solid {PALETTE["warning_border"]};
            border-left: 4px solid #D97706;
            border-radius: 12px;
            padding: 14px 16px;
            color: {PALETTE["warning_text"]};
            font-size: 0.87rem;
            line-height: 1.55;
            margin: 0.9rem 0;
            box-shadow: 0 2px 6px rgba(122, 92, 0, 0.06);
        }}
        .minimal-warning-title {{
            font-weight: 600;
            margin-bottom: 4px;
        }}

        /* Pembatas tipis */
        hr {{
            border: none;
            border-top: 1px solid {PALETTE["border"]};
            margin: 1.35rem 0;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str | None = None, badge: str = "U-Net Segmentasi Longsor") -> None:
    """Tampilkan header banner biru navy modern di bagian atas halaman."""
    sub_html = f"<p class='navy-hero-sub'>{html.escape(subtitle)}</p>" if subtitle else ""
    st.markdown(
        f"""
        <div class="navy-hero-header">
            <div class="navy-hero-badge">{html.escape(badge)}</div>
            <div class="navy-hero-title" role="heading" aria-level="1">{html.escape(title)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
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


def render_step_card(step_label: str, title: str, body: str) -> None:
    """Render kartu informasi/langkah kerja berbingkai navy."""
    st.markdown(
        f"""
        <div class="minimal-card minimal-step-card">
            <div class="minimal-card-step">{html.escape(step_label)}</div>
            <div class="minimal-card-title">{html.escape(title)}</div>
            <div class="minimal-card-body">{html.escape(body)}</div>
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
    """Terapkan tata letak Plotly simple_white dengan palet biru navy & abu-abu."""
    fig.update_layout(
        template="simple_white",
        title=dict(text=title, font=dict(size=14, color=str(PALETTE["navy_dark"]))),
        font=dict(family="Inter, sans-serif", size=12, color=str(PALETTE["text_primary"])),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        margin=dict(l=45, r=20, t=44 if title else 20, b=42),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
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
