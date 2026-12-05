"""Prapemrosesan dan degradasi citra.

Semua fungsi di sini identik dengan code_training_final_v2, sehingga citra yang
masuk ke model diproses dengan cara yang sama seperti data uji penelitian.
"""

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from core.config import IMAGE_SIZE


def center_crop_224(img: Image.Image) -> tf.Tensor:
    """Center crop 224 x 224 tanpa resize (sama dengan crop_224(training=False)).

    Citra dengan sisi terpendek < 224 px diperbesar seperlunya dulu tanpa
    mengubah rasio sisi, baru dipotong di tengah.
    """
    image = tf.convert_to_tensor(np.array(img, dtype=np.float32))
    h = tf.cast(tf.shape(image)[0], tf.float32)
    w = tf.cast(tf.shape(image)[1], tf.float32)

    # Skala dihitung dalam float32 seperti versi asli, agar ukuran hasil resize
    # sama persis hingga pembulatan terakhir.
    scale = float(tf.maximum(1.0, IMAGE_SIZE / tf.minimum(h, w)))
    if scale > 1.0:
        new_size = [int(np.ceil(float(h) * scale)), int(np.ceil(float(w) * scale))]
        image = tf.image.resize(image, new_size, method="bilinear")

    top = (image.shape[0] - IMAGE_SIZE) // 2
    left = (image.shape[1] - IMAGE_SIZE) // 2
    return tf.image.crop_to_bounding_box(image, top, left, IMAGE_SIZE, IMAGE_SIZE)


def apply_lr112(image: tf.Tensor) -> tf.Tensor:
    """Resolusi rendah: turunkan ke 112 x 112 lalu naikkan lagi ke 224 x 224."""
    small = tf.image.resize(image, [112, 112], method="bilinear", antialias=True)
    return tf.image.resize(small, [IMAGE_SIZE, IMAGE_SIZE], method="bilinear", antialias=True)


def apply_jpeg65(image: tf.Tensor) -> tf.Tensor:
    """Kompresi JPEG dengan quality factor 65."""
    image_uint8 = tf.cast(tf.clip_by_value(image, 0.0, 255.0), tf.uint8)
    encoded = tf.io.encode_jpeg(image_uint8, quality=65)
    return tf.cast(tf.io.decode_jpeg(encoded, channels=3), tf.float32)


def _gaussian_kernel(sigma: float = 3.0, radius: int = 9) -> tf.Tensor:
    coords = tf.range(-radius, radius + 1, dtype=tf.float32)
    gx, gy = tf.meshgrid(coords, coords)
    kernel = tf.exp(-(gx ** 2 + gy ** 2) / (2.0 * sigma ** 2))
    kernel = kernel / tf.reduce_sum(kernel)
    return tf.tile(kernel[:, :, tf.newaxis, tf.newaxis], [1, 1, 3, 1])


_GAUSS_KERNEL = _gaussian_kernel()


def apply_blur_sigma3(image: tf.Tensor) -> tf.Tensor:
    """Gaussian blur sigma = 3 (kernel 19 x 19, padding reflect)."""
    padded = tf.pad(image[tf.newaxis, ...], [[0, 0], [9, 9], [9, 9], [0, 0]], mode="REFLECT")
    out = tf.nn.depthwise_conv2d(padded, _GAUSS_KERNEL, strides=[1, 1, 1, 1], padding="VALID")
    return tf.squeeze(out, axis=0)


# Empat kondisi pengujian penelitian. None berarti tanpa degradasi.
CONDITIONS = {
    "Pristine": None,
    "LR112": apply_lr112,
    "JPEG QF65": apply_jpeg65,
    "Gaussian blur σ = 3": apply_blur_sigma3,
}


def prepare_image(img: Image.Image, condition: str) -> tf.Tensor:
    """Center crop lalu terapkan degradasi sesuai kondisi. Hasil: tensor 224 x 224 x 3 (0-255)."""
    cropped = center_crop_224(img)
    degrade = CONDITIONS[condition]
    return degrade(cropped) if degrade is not None else cropped


def to_preview(image: tf.Tensor) -> Image.Image:
    """Ubah tensor menjadi gambar PIL untuk ditampilkan."""
    return Image.fromarray(tf.cast(tf.clip_by_value(image, 0, 255), tf.uint8).numpy())


def to_model_input(image: tf.Tensor) -> np.ndarray:
    """Tambah dimensi batch dan normalisasi ke [-1, 1] sesuai MobileNetV2."""
    return preprocess_input(tf.expand_dims(image, 0).numpy())
