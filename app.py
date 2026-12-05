"""
MobileNetV2 Real vs AI-Generated Image Detector (Streamlit + TensorFlow/Keras)

Berkas ini hanya mengatur alur halaman:
  sidebar -> muat model -> unggah citra -> pratinjau -> tombol -> hasil -> unduh CSV.
Logika perhitungan ada di folder core/, tampilan ada di folder ui/.

Jalankan lokal:  streamlit run app.py
"""

import streamlit as st
from PIL import Image, UnidentifiedImageError

from core.config import SCENARIOS
from core.inference import Prediction, predict, to_dataframe
from core.model_loader import find_model_path, load_model
from core.preprocessing import CONDITIONS, prepare_image, to_model_input, to_preview
from ui.components import render_comparison, render_header, render_preview, render_single_result
from ui.styles import apply_styles

VIEW_SINGLE = "Model Tunggal"
VIEW_COMPARE = "Komparasi 4 Model"

st.set_page_config(
    page_title="MobileNetV2 Real vs AI-Generated Detector",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_styles()


@st.cache_resource(show_spinner="Memuat empat model...")
def load_all_models():
    """Dimuat sekali saja per server, lalu dipakai ulang oleh semua pengunjung."""
    models, errors = {}, []
    for scenario in SCENARIOS.values():
        path = find_model_path(scenario)
        model, info = load_model(path)
        if model is None:
            errors.append(f"{scenario.name}: {info}")
        else:
            models[scenario.id] = (model, path.name)
    return models, errors


# 1. Sidebar
st.sidebar.markdown("### Pengaturan Evaluasi")
view = st.sidebar.radio("Mode Tampilan", [VIEW_SINGLE, VIEW_COMPARE])
st.sidebar.markdown("---")
# Pilihan skenario hanya relevan untuk Model Tunggal; pada komparasi keempat model ditampilkan.
# Pilihan terakhir disimpan agar tidak kembali ke S1 setelah pindah mode.
scenario_id = None
if view == VIEW_SINGLE:
    options = list(SCENARIOS)
    last = st.session_state.get("last_scenario_id", options[0])
    scenario_id = st.sidebar.selectbox(
        "Skenario Model", options, index=options.index(last),
        format_func=lambda k: SCENARIOS[k].name,
    )
    st.session_state["last_scenario_id"] = scenario_id
    st.sidebar.markdown("---")
condition = st.sidebar.radio(
    "Kondisi Citra Uji", list(CONDITIONS),
    help="Degradasi yang sama dengan kondisi pengujian penelitian",
)

# 2. Model
render_header()
models, load_errors = load_all_models()
if load_errors:
    st.error(
        "Model berikut gagal dimuat, letakkan berkas .keras di folder models/:\n\n"
        + "\n\n".join(load_errors)
    )
    st.stop()

# 3. Unggah citra
uploaded = st.file_uploader(
    "Unggah Citra Uji (Format JPG, JPEG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"]
)
if uploaded is None:
    st.info("Silakan unggah citra uji (JPG, JPEG, PNG, WEBP).")
    st.stop()

try:
    original = Image.open(uploaded).convert("RGB")
except (UnidentifiedImageError, OSError):
    st.error("Berkas citra tidak dapat dibaca atau rusak. Unggah berkas citra yang valid.")
    st.stop()

# 4. Pratinjau
processed = prepare_image(original, condition)
render_preview(original, to_preview(processed), condition)

# 5. Inferensi, hanya setelah tombol ditekan.
# Keempat model selalu dijalankan sekaligus, jadi pindah mode tampilan tidak perlu inferensi ulang.
# "signature" mencatat citra dan kondisi terakhir; jika berubah, hasil lama tidak ditampilkan.
button_label = "Klasifikasi Citra" if view == VIEW_SINGLE else "Komparasi 4 Model"
signature = (uploaded.name, uploaded.size, condition)

if st.button(button_label, use_container_width=True):
    batch = to_model_input(processed)
    st.session_state["predictions"] = [
        predict(model, batch, SCENARIOS[sid], filename)
        for sid, (model, filename) in models.items()
    ]
    st.session_state["signature"] = signature

if st.session_state.get("signature") != signature:
    st.info(f"Tekan tombol **{button_label}** untuk menjalankan klasifikasi.")
    st.stop()

predictions: list[Prediction] = st.session_state["predictions"]

# 6. Hasil
if view == VIEW_SINGLE:
    selected = next(p for p in predictions if p.scenario.id == scenario_id)
    render_single_result(selected, show_s1_warning=(scenario_id == "S1" and condition != "Pristine"))
else:
    render_comparison(predictions)

# 7. Unduh CSV
csv = to_dataframe(predictions, uploaded.name, condition).to_csv(index=False).encode("utf-8")
st.download_button(
    "Unduh Hasil Klasifikasi (CSV)", csv,
    file_name=f"hasil_klasifikasi_{uploaded.name}.csv", mime="text/csv",
)
