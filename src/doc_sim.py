"""Synthetic B2B commercial invoice scan generator with skew, illumination shadow, and OCR noise."""
from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np


def render_invoice_scan(seed: int = 10, skew_deg: float = 3.2) -> Tuple[np.ndarray, str, Dict]:
    """Return (skewed_noisy_scan_bgr, raw_ocr_text_with_noise, ground_truth_dict)."""
    rng = np.random.default_rng(seed)
    inv_no = f"INV-2026-{rng.integers(4100, 9899)}"
    hs_code = str(rng.choice(["6403.99.00", "6403.51.00", "6404.11.00"]))
    incoterm = str(rng.choice(["FOB CHITTAGONG", "CIF ROTTERDAM", "FOB DHAKA AIR"]))
    qty1, rate1 = int(rng.integers(400, 1200)), round(float(rng.uniform(14.5, 26.0)), 2)
    qty2, rate2 = int(rng.integers(250, 900)), round(float(rng.uniform(11.0, 21.5)), 2)
    sub1, sub2 = round(qty1 * rate1, 2), round(qty2 * rate2, 2)
    total = round(sub1 + sub2, 2)
    cartons = int(np.ceil((qty1 + qty2) / 12))
    net_kg = round((qty1 + qty2) * 0.85, 1)
    gross_kg = round(net_kg * 1.14, 1)

    gt = {
        "invoice_no": inv_no,
        "hs_code": hs_code,
        "incoterm": incoterm,
        "cartons": cartons,
        "net_weight_kg": net_kg,
        "gross_weight_kg": gross_kg,
        "line_totals": [sub1, sub2],
        "invoice_total_usd": total,
    }

    # Draw realistic commercial invoice page on white paper
    h, w = 720, 560
    page = np.full((h, w, 3), 248, dtype=np.uint8)
    cv2.rectangle(page, (28, 28), (w - 28, h - 28), (50, 55, 65), 2)
    cv2.putText(page, "COMMERCIAL INVOICE", (155, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (20, 30, 45), 2, cv2.LINE_AA)
    cv2.line(page, (40, 88), (w - 40, 88), (60, 70, 85), 2)

    header_lines = [
        f"Invoice No: {inv_no}",
        f"Incoterms:  {incoterm}",
        f"HS Code:    {hs_code}",
        f"Cartons:    {cartons} CTNS  |  Net: {net_kg:.1f} KG  |  Gross: {gross_kg:.1f} KG",
    ]
    y = 122
    for ln in header_lines:
        cv2.putText(page, ln, (46, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (30, 35, 42), 1, cv2.LINE_AA)
        y += 30

    # Table grid
    ty0, ty1 = 260, 460
    cv2.rectangle(page, (42, ty0), (w - 42, ty1), (40, 48, 60), 2)
    cv2.line(page, (42, ty0 + 38), (w - 42, ty0 + 38), (40, 48, 60), 2)
    cv2.line(page, (42, ty0 + 100), (w - 42, ty0 + 100), (140, 148, 160), 1)
    cv2.line(page, (42, ty0 + 150), (w - 42, ty0 + 150), (140, 148, 160), 1)
    for cx in (250, 330, 420):
        cv2.line(page, (cx, ty0), (cx, ty1), (140, 148, 160), 1)

    cv2.putText(page, "Description", (52, ty0 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (20, 30, 45), 1, cv2.LINE_AA)
    cv2.putText(page, "Qty", (265, ty0 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (20, 30, 45), 1, cv2.LINE_AA)
    cv2.putText(page, "Unit $", (342, ty0 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (20, 30, 45), 1, cv2.LINE_AA)
    cv2.putText(page, "Amount $", (430, ty0 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (20, 30, 45), 1, cv2.LINE_AA)

    cv2.putText(page, "Men Leather Derby", (52, ty0 + 74), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 35, 42), 1, cv2.LINE_AA)
    cv2.putText(page, f"{qty1}", (265, ty0 + 74), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 35, 42), 1, cv2.LINE_AA)
    cv2.putText(page, f"{rate1:.2f}", (342, ty0 + 74), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 35, 42), 1, cv2.LINE_AA)
    cv2.putText(page, f"{sub1:,.2f}", (428, ty0 + 74), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 35, 42), 1, cv2.LINE_AA)

    cv2.putText(page, "Suede Penny Loafer", (52, ty0 + 130), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 35, 42), 1, cv2.LINE_AA)
    cv2.putText(page, f"{qty2}", (265, ty0 + 130), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 35, 42), 1, cv2.LINE_AA)
    cv2.putText(page, f"{rate2:.2f}", (342, ty0 + 130), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 35, 42), 1, cv2.LINE_AA)
    cv2.putText(page, f"{sub2:,.2f}", (428, ty0 + 130), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 35, 42), 1, cv2.LINE_AA)

    cv2.putText(page, f"TOTAL USD: {total:,.2f}", (310, 515), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (15, 25, 40), 2, cv2.LINE_AA)

    # Apply realistic scanner rotation + uneven lighting + speckle noise
    M = cv2.getRotationMatrix2D((w / 2, h / 2), skew_deg, 1.0)
    warped = cv2.warpAffine(page, M, (w, h), borderValue=(228, 226, 220))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    shadow = 1.0 - 0.14 * (xx / w) - 0.08 * (yy / h)
    noisy = np.clip(warped.astype(np.float32) * shadow[:, :, None] + rng.normal(0, 5.5, warped.shape), 0, 255).astype(np.uint8)

    # Simulate raw OCR text (with occasional O/0 or S/5 confusion to test validator)
    corrupt_total = total
    if seed % 7 == 0:
        corrupt_total = round(total + 100.0, 2)  # simulated OCR digit read error
    ocr_text = "\n".join([
        "COMMERCIAL INVOICE",
        f"Invoice No: {inv_no.replace('0', 'O') if seed % 5 == 0 else inv_no}",
        f"Incoterms: {incoterm}",
        f"HS Code: {hs_code}",
        f"Cartons: {cartons} CTNS | Net: {net_kg:.1f} KG | Gross: {gross_kg:.1f} KG",
        f"LINE 1 | Men Leather Derby | {qty1} | {rate1:.2f} | {sub1:,.2f}",
        f"LINE 2 | Suede Penny Loafer | {qty2} | {rate2:.2f} | {sub2:,.2f}",
        f"TOTAL USD: {corrupt_total:,.2f}",
    ])
    return noisy, ocr_text, gt
