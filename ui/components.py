"""Komponen tampilan. Fungsi di sini hanya menggambar, tidak menghitung apa pun."""

import streamlit as st
from PIL import Image

from core.config import LABEL_AI, LABEL_REAL
from core.inference import Prediction, consensus

# Warna per label: (kelas badge, warna teks kartu, warna kalimat konsensus)
_LABEL_STYLE = {
    LABEL_REAL: ("badge-real", "#10b981", "#059669"),
    LABEL_AI: ("badge-ai", "#ef4444", "#dc2626"),
}
_AMBIGU_STYLE = ("badge-ambigu", "#f59e0b", "#92400e")


def _style(label: str) -> tuple[str, str, str]:
    return _LABEL_STYLE.get(label, _AMBIGU_STYLE)


def render_header() -> None:
    st.markdown(
        """
        <div class="ios-header">
            <h3>Klasifikasi Citra Real vs AI-Generated</h3>
            <span>Evaluasi Robustness 4 Skenario Pelatihan MobileNetV2</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_preview(original: Image.Image, processed: Image.Image, condition: str) -> None:
    st.markdown("##### Pratinjau Citra Uji")
    col_original, col_processed, _ = st.columns([1, 1, 2])
    with col_original:
        w, h = original.size
        st.caption(f"**Citra Unggahan** ({w}×{h} px)")
        st.image(original, width=250)
    with col_processed:
        st.caption(f"**Citra Inferensi** (224×224 px, {condition})")
        st.image(processed, width=250)


def render_single_result(p: Prediction, show_s1_warning: bool) -> None:
    badge_class, _, _ = _style(p.label)
    st.markdown(
        f"""
        <div class="ios-card">
            <span class="eyebrow">Hasil Klasifikasi ({p.scenario.name})</span>
            <div><span class="badge {badge_class}">{p.label}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Probabilitas AI", f"{p.prob_ai * 100:.2f}%")
    m2.metric("Probabilitas Real", f"{p.prob_real * 100:.2f}%")
    m3.metric("Threshold Model", f"{p.scenario.threshold:.2f}")
    m4.metric("Waktu Inferensi", f"{p.latency_ms} ms")
    st.progress(p.prob_ai, text=f"Skor AI: {p.prob_ai * 100:.1f}%")

    if show_s1_warning:
        st.warning(
            "Model S1 hanya dilatih dengan citra pristine, sehingga prediksinya pada citra "
            "terdegradasi cenderung kurang andal."
        )


def render_comparison(predictions: list[Prediction]) -> None:
    leader, counts = consensus(predictions)
    total_ms = sum(p.latency_ms for p in predictions)

    if leader is None:
        detail = ", ".join(f"{label}: {n}" for label, n in counts.items())
        summary, color = f"Tidak ada mayoritas ({detail})", "#475569"
    else:
        summary = (
            f"<strong>{counts[leader]} dari {len(predictions)} model</strong> menyimpulkan "
            f"citra ini sebagai <strong>{leader}</strong>"
        )
        color = _style(leader)[2]

    st.markdown(
        f"""
        <div class="ios-card">
            <h4 style="margin: 0; font-size: 1rem; font-weight: 700;">Konsensus Empat Model</h4>
            <p style="margin: 4px 0 0 0; font-size: 0.85rem; color: {color};">
                {summary} (total waktu inferensi: {total_ms:.1f} ms)
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for col, p in zip(st.columns(len(predictions)), predictions):
        with col:
            st.markdown(
                f"""
                <div class="model-card">
                    <div class="title">{p.scenario.name}</div>
                    <div class="meta">Threshold: {p.scenario.threshold:.2f} · {p.latency_ms} ms</div>
                    <div class="label" style="color: {_style(p.label)[1]};">{p.label}</div>
                    <div class="probs">AI: <b>{p.prob_ai * 100:.1f}%</b> · Real: <b>{p.prob_real * 100:.1f}%</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(p.prob_ai)
