"""Mencari dan memuat berkas model .keras."""

import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import tensorflow as tf

from core.config import IMAGE_SIZE, MODELS_DIR, Scenario


def find_model_path(scenario: Scenario) -> Path:
    """Pakai nama berkas standar. Jika tidak ada, cari .keras yang namanya memuat id skenario (mis. 's1')."""
    default = MODELS_DIR / scenario.filename
    if default.exists():
        return default
    if MODELS_DIR.exists():
        for path in sorted(MODELS_DIR.glob("*.keras")):
            if scenario.id.lower() in path.name.lower():
                return path
    return default


def build_mobilenetv2_architecture() -> tf.keras.Model:
    """Arsitektur sama dengan pelatihan: MobileNetV2 -> GAP -> Dropout(0.3) -> Dense(1, sigmoid)."""
    base = tf.keras.applications.MobileNetV2(
        weights=None, include_top=False, input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)
    )
    inputs = tf.keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    return tf.keras.Model(inputs, outputs)


def _load_with_keras3(path: Path):
    import keras
    return keras.models.load_model(path, compile=False, safe_mode=False)


def _load_with_tf_keras(path: Path):
    return tf.keras.models.load_model(path, compile=False, safe_mode=False)


def _load_weights_from_archive(path: Path):
    """Cadangan: ambil berkas bobot dari dalam arsip .keras lalu pasang ke arsitektur yang sama."""
    with zipfile.ZipFile(path) as archive:
        names = [n for n in archive.namelist() if n.endswith(".weights.h5")]
        if not names:
            raise ValueError("arsip tidak berisi .weights.h5")
        with tempfile.NamedTemporaryFile(suffix=".weights.h5", delete=False) as tmp:
            tmp.write(archive.read(names[0]))
            tmp_path = tmp.name
    try:
        model = build_mobilenetv2_architecture()
        model.load_weights(tmp_path)
        return model
    finally:
        os.remove(tmp_path)


_LOADERS = [
    ("Keras 3", _load_with_keras3),
    ("tf.keras", _load_with_tf_keras),
    ("Bobot dari arsip .keras", _load_weights_from_archive),
]


def load_model(path: Path) -> tuple[tf.keras.Model | None, str]:
    """Coba tiap cara pemuatan berurutan.

    Mengembalikan (model, nama metode) jika berhasil, atau (None, pesan galat) jika semua gagal.
    Model tidak pernah dijalankan dengan bobot acak.
    """
    if not path.exists():
        return None, f"Berkas tidak ditemukan: {path.name}"

    errors = []
    for method, loader in _LOADERS:
        if method == "Bobot dari arsip .keras" and not zipfile.is_zipfile(path):
            continue
        try:
            model = loader(path)
        except Exception as exc:  # noqa: BLE001 - lanjut ke cara berikutnya
            errors.append(f"{method}: {exc}")
            continue
        # Pemanasan agar waktu inferensi pertama tidak memuat waktu pembentukan graf.
        model.predict(np.zeros((1, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.float32), verbose=0)
        return model, method

    return None, " | ".join(errors)
