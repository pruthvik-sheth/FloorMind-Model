"""
Prompt engineering utilities for floor plan generation.

Two modes:
  1. Sidecar captions — read from a .txt file next to each image (preferred).
  2. Generated captions — build a prompt from dataset metadata (fallback).
"""

import os
from pathlib import Path
from typing import Optional, Dict


# ── Sidecar caption loader ──────────────────────────────────────────────────

def load_caption_sidecar(image_path: str) -> Optional[str]:
    """
    Load caption from a .txt file with the same name as the image.
    e.g. floor_001.png → floor_001.txt

    Returns None if no sidecar exists.
    """
    txt_path = Path(os.path.splitext(image_path)[0] + ".txt")
    if txt_path.exists():
        return txt_path.read_text(encoding="utf-8").strip()
    return None


# ── Metadata-based prompt builder ───────────────────────────────────────────

_STYLES = ["modern", "contemporary", "traditional", "minimalist", "industrial", "luxury"]
_TYPES = ["apartment", "house", "condo", "loft", "studio", "penthouse", "villa"]
_FEATURES = [
    "open concept layout", "split level design", "L-shaped configuration",
    "with balcony", "with garage", "with walk-in closet", "with ensuite bathroom",
    "featuring island kitchen", "with home office", "with laundry room",
]


def build_prompt(
    metadata: Optional[Dict] = None,
    index: int = 0,
    prefix: str = "architectural floor plan",
    suffix: str = "detailed blueprint, professional architectural drawing, clean lines",
) -> str:
    """
    Build a text prompt from floor plan metadata, or generate a diverse one by index.

    Args:
        metadata: Row from the CSV (may contain 'description', 'room_count', etc.)
        index: Dataset index used to cycle through templates when metadata is absent.
        prefix: Always prepended to the prompt.
        suffix: Always appended to the prompt.

    Returns:
        A prompt string.
    """
    # Prefer explicit description from metadata
    if metadata is not None:
        desc = metadata.get("description", "")
        if isinstance(desc, str) and len(desc) > 10:
            return f"{prefix}, {desc}, {suffix}"

    # Fallback: build from template
    style = _STYLES[index % len(_STYLES)]
    type_ = _TYPES[index % len(_TYPES)]
    room_count = (index % 5) + 1
    feature = _FEATURES[index % len(_FEATURES)]

    return (
        f"{prefix}, {style} {type_} with {room_count} rooms, "
        f"{feature}, {suffix}"
    )
