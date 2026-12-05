"""Konstanta dan daftar skenario. Semua angka yang dipakai di aplikasi ada di sini."""

from dataclasses import dataclass
from pathlib import Path

# Lokasi folder models/ dihitung dari lokasi berkas ini,
# sehingga aplikasi tetap jalan dari folder kerja mana pun (lokal maupun server).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

IMAGE_SIZE = 224
THRESHOLD = 0.5
# "Ambigu" (reject option, Hendrickx et al., 2024) jika max(p, 1 - p) < 0,55,
# yaitu 0,45 < p < 0,55.
AMBIGU_CONFIDENCE = 0.55

LABEL_REAL = "Real Image"
LABEL_AI = "AI-Generated"
LABEL_AMBIGU = "Ambigu"


@dataclass(frozen=True)
class Scenario:
    id: str
    name: str
    filename: str
    threshold: float = THRESHOLD


SCENARIOS: dict[str, Scenario] = {
    s.id: s
    for s in [
        Scenario("S1", "S1 (Pristine)", "final_S1_pristine_finetuned_best.keras"),
        Scenario("S2", "S2 (Structured)", "final_S2_structured_finetuned_best.keras"),
        Scenario("S3", "S3 (Random Mix)", "final_S3_random_mix_finetuned_best.keras"),
        Scenario("S4", "S4 (Degraded-Only)", "final_S4_degraded_only_finetuned_best.keras"),
    ]
}
