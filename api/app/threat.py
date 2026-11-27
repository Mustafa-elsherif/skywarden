"""Threat read-out derived from detections.

A transparent, rule-based assessment (no hidden model): it combines how many
drones are present, the detector's confidence, and how large the nearest drone
appears in frame (a proxy for proximity). The weighting is documented so the
read-out can be explained to an operator.
"""
from __future__ import annotations

LEVELS = ["clear", "caution", "elevated", "critical"]


def assess(detections: list[dict], image_w: int, image_h: int) -> dict:
    drones = [d for d in detections if d["label"] == "drone"]
    if not drones:
        return {
            "level": "clear",
            "score": 0.0,
            "count": 0,
            "headline": "No drone detected",
            "detail": "No airborne drone signature was found in this frame.",
        }

    frame_area = max(1.0, float(image_w * image_h))
    max_conf = max(d["score"] for d in drones)
    largest = max(
        ((d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]) / frame_area)
        for d in drones
    )
    proximity = min(1.0, largest * 12.0)  # small drones fill little of the frame

    score = round(0.55 * max_conf + 0.30 * proximity + 0.15 * min(1.0, len(drones) / 3), 3)

    if score >= 0.75:
        level, headline = "critical", "Drone at close range"
    elif score >= 0.55:
        level, headline = "elevated", "Confirmed drone in airspace"
    elif score >= 0.35:
        level, headline = "caution", "Probable drone detected"
    else:
        level, headline = "caution", "Low-confidence drone signature"

    plural = "drones" if len(drones) > 1 else "drone"
    detail = (
        f"{len(drones)} {plural} detected, peak confidence {max_conf:.0%}. "
        f"Nearest drone occupies {largest:.1%} of the frame."
    )
    return {
        "level": level,
        "score": score,
        "count": len(drones),
        "headline": headline,
        "detail": detail,
        "max_confidence": round(max_conf, 4),
    }
