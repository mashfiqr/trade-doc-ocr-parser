"""OpenCV deskew + morphological table segmentation + invoice field & arithmetic auditor."""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class ParsedInvoice:
    invoice_no: Optional[str]
    hs_code: Optional[str]
    incoterm: Optional[str]
    cartons: Optional[int]
    net_weight_kg: Optional[float]
    gross_weight_kg: Optional[float]
    line_totals: List[float]
    invoice_total_usd: Optional[float]
    detected_skew_deg: float
    table_bbox: Optional[Tuple[int, int, int, int]]
    arithmetic_ok: bool
    weight_check_ok: bool
    audit_status: str

    def to_dict(self) -> Dict:
        return asdict(self)


def deskew_and_detect_table(bgr: np.ndarray) -> Tuple[np.ndarray, float, Optional[Tuple[int, int, int, int]]]:
    """Estimate document skew via Hough line angles, rotate back, and locate main table ROI."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blur, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=100, minLineLength=120, maxLineGap=15)

    angles = []
    if lines is not None:
        for ln in lines[:, 0]:
            x1, y1, x2, y2 = ln
            ang = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            if -20.0 <= ang <= 20.0:
                angles.append(ang)
    skew = float(np.median(angles)) if angles else 0.0

    h, w = bgr.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), skew, 1.0)
    deskewed = cv2.warpAffine(bgr, M, (w, h), flags=cv2.INTER_CUBIC, borderValue=(248, 248, 248))

    # Detect table grid via morphological horizontal + vertical line intersection
    dgray = cv2.cvtColor(deskewed, cv2.COLOR_BGR2GRAY)
    bw = cv2.adaptiveThreshold(dgray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 8)
    h_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    v_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
    h_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, h_kern)
    v_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, v_kern)
    grid = cv2.dilate(cv2.bitwise_or(h_lines, v_lines), cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    contours, _ = cv2.findContours(grid, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    best_bbox = None
    best_area = 0
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = cw * ch
        # Exclude outer page border (which covers >80% of page)
        if 0.08 * h * w < area < 0.65 * h * w and area > best_area:
            best_area = area
            best_bbox = (x, y, x + cw, y + ch)

    return deskewed, round(skew, 2), best_bbox


def _to_float(s: str) -> float:
    return float(s.replace(",", "").strip())


def parse_invoice_document(bgr: np.ndarray, ocr_text: str) -> Tuple[ParsedInvoice, np.ndarray]:
    deskewed, skew, table_bbox = deskew_and_detect_table(bgr)

    inv_m = re.search(r"Invoice\s*No[:\s]+([A-Z0-9\-]+)", ocr_text, re.I)
    inv_no = inv_m.group(1).upper().replace("O", "0") if inv_m else None
    if inv_no and inv_no.startswith("INV-2026-"):
        pass

    hs_m = re.search(r"HS\s*Code[:\s]+(\d{4}\.\d{2}\.\d{2})", ocr_text, re.I)
    inc_m = re.search(r"Incoterms[:\s]+([A-Z\s]+)", ocr_text)
    ctn_m = re.search(r"Cartons[:\s]+(\d+)", ocr_text, re.I)
    net_m = re.search(r"Net[:\s]+([\d,.]+)\s*KG", ocr_text, re.I)
    grs_m = re.search(r"Gross[:\s]+([\d,.]+)\s*KG", ocr_text, re.I)
    tot_m = re.search(r"TOTAL\s*USD[:\s]+([\d,]+\.\d{2})", ocr_text, re.I)

    line_totals = [_to_float(m) for m in re.findall(r"LINE\s*\d+.*\|\s*([\d,]+\.\d{2})", ocr_text)]
    inv_total = _to_float(tot_m.group(1)) if tot_m else None
    net_kg = _to_float(net_m.group(1)) if net_m else None
    gross_kg = _to_float(grs_m.group(1)) if grs_m else None

    arith_ok = bool(inv_total is not None and line_totals and abs(sum(line_totals) - inv_total) < 0.05)
    weight_ok = bool(net_kg is not None and gross_kg is not None and gross_kg > net_kg)

    if arith_ok and weight_ok and inv_no and hs_m:
        status = "ERP_READY"
    elif not arith_ok:
        status = "FLAG_TOTAL_MISMATCH"
    else:
        status = "MANUAL_REVIEW"

    parsed = ParsedInvoice(
        invoice_no=inv_no,
        hs_code=hs_m.group(1) if hs_m else None,
        incoterm=inc_m.group(1).strip() if inc_m else None,
        cartons=int(ctn_m.group(1)) if ctn_m else None,
        net_weight_kg=net_kg,
        gross_weight_kg=gross_kg,
        line_totals=line_totals,
        invoice_total_usd=inv_total,
        detected_skew_deg=skew,
        table_bbox=table_bbox,
        arithmetic_ok=arith_ok,
        weight_check_ok=weight_ok,
        audit_status=status,
    )
    return parsed, deskewed
