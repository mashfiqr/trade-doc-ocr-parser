"""Benchmark evaluation and visual pipeline screenshot for trade-doc-ocr-parser."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from src.doc_sim import render_invoice_scan
from src.parser import parse_invoice_document


def run_benchmark(out_dir: Path) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    n_docs = 35
    skew_errors, table_found = [], 0
    field_hits = {"invoice_no": 0, "hs_code": 0, "cartons": 0, "weights": 0}
    arith_caught = arith_injected = 0
    sample_vis = None
    audit_log = []

    for i in range(n_docs):
        seed = 10 + i
        true_skew = float(np.linspace(-6.5, 6.5, n_docs)[i])
        scan, ocr_text, gt = render_invoice_scan(seed=seed, skew_deg=true_skew)
        parsed, deskewed = parse_invoice_document(scan, ocr_text)

        skew_errors.append(abs(parsed.detected_skew_deg - (-true_skew)))
        if parsed.table_bbox is not None:
            table_found += 1
        if parsed.invoice_no == gt["invoice_no"]:
            field_hits["invoice_no"] += 1
        if parsed.hs_code == gt["hs_code"]:
            field_hits["hs_code"] += 1
        if parsed.cartons == gt["cartons"]:
            field_hits["cartons"] += 1
        if parsed.net_weight_kg == gt["net_weight_kg"] and parsed.gross_weight_kg == gt["gross_weight_kg"]:
            field_hits["weights"] += 1

        if seed % 7 == 0:
            arith_injected += 1
            if parsed.audit_status == "FLAG_TOTAL_MISMATCH":
                arith_caught += 1

        if i < 6:
            audit_log.append({
                "inv": parsed.invoice_no or "ERR",
                "hs": parsed.hs_code or "ERR",
                "skew": f"{true_skew:+.1f}° → {parsed.detected_skew_deg:+.1f}°",
                "sum_lines": f"${sum(parsed.line_totals):,.2f}",
                "inv_total": f"${(parsed.invoice_total_usd or 0):,.2f}",
                "status": parsed.audit_status,
            })
        if i == 25:
            sample_vis = (scan, deskewed, parsed, true_skew)

    metrics = {
        "documents_tested": n_docs,
        "skew_mae_deg": round(float(np.mean(skew_errors)), 3),
        "table_roi_detection_pct": round(table_found / n_docs * 100.0, 1),
        "invoice_no_accuracy_pct": round(field_hits["invoice_no"] / n_docs * 100.0, 1),
        "hs_code_accuracy_pct": round(field_hits["hs_code"] / n_docs * 100.0, 1),
        "cartons_accuracy_pct": round(field_hits["cartons"] / n_docs * 100.0, 1),
        "weights_accuracy_pct": round(field_hits["weights"] / n_docs * 100.0, 1),
        "arithmetic_mismatch_recall_pct": round(arith_caught / max(arith_injected, 1) * 100.0, 1),
    }
    (out_dir / "eval_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Render visual OCR pipeline screenshot
    scan, deskewed, parsed, true_skew = sample_vis
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    fig = plt.figure(figsize=(14, 7.8), facecolor="#F8FAFC")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.35, 0.95], hspace=0.30, wspace=0.22, left=0.04, right=0.97, top=0.86, bottom=0.06)

    fig.text(0.04, 0.935, "TRADE-DOC-OCR-PARSER  |  Commercial Invoice Deskew, Table ROI & ERP Audit", color="#0F172A", fontsize=14, fontweight="bold")
    fig.text(0.04, 0.903, f"35 Scanned Invoices  •  Skew MAE: {metrics['skew_mae_deg']:.2f}°  •  Table ROI Recall: {metrics['table_roi_detection_pct']:.1f}%  •  Arithmetic Error Catch: {metrics['arithmetic_mismatch_recall_pct']:.1f}%",
             color="#475569", fontsize=10)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(cv2.cvtColor(scan, cv2.COLOR_BGR2RGB))
    ax1.set_title(f"1. Skewed Scan Input ({true_skew:+.1f}°)", color="#0F172A", fontsize=10.5, fontweight="bold", pad=6)
    ax1.axis("off")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(cv2.cvtColor(deskewed, cv2.COLOR_BGR2RGB))
    if parsed.table_bbox:
        x1, y1, x2, y2 = parsed.table_bbox
        ax2.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2.2, edgecolor="#16A34A", facecolor="none"))
        ax2.text(x1 + 4, y1 - 8, "Detected Table ROI", color="#15803D", fontsize=8.5, fontweight="bold",
                 bbox=dict(facecolor="#DCFCE7", edgecolor="#16A34A", pad=1.5))
    ax2.set_title(f"2. Deskewed ({parsed.detected_skew_deg:+.1f}°) + Table ROI", color="#0F172A", fontsize=10.5, fontweight="bold", pad=6)
    ax2.axis("off")

    ax3 = fig.add_subplot(gs[0, 2], facecolor="#FFFFFF")
    labels = ["Invoice No\n(O→0 Fix)", "HS Code", "Cartons", "Net/Gross\nWeights", "Table ROI", "Sum Audit\nCatch"]
    vals = [
        metrics["invoice_no_accuracy_pct"],
        metrics["hs_code_accuracy_pct"],
        metrics["cartons_accuracy_pct"],
        metrics["weights_accuracy_pct"],
        metrics["table_roi_detection_pct"],
        metrics["arithmetic_mismatch_recall_pct"],
    ]
    bars = ax3.barh(labels, vals, color="#2563EB", height=0.58)
    ax3.set_xlim(0, 118)
    ax3.set_title("3. Field & Audit Benchmark (%)", color="#0F172A", fontsize=10.5, fontweight="bold", pad=6)
    ax3.grid(axis="x", color="#E2E8F0", linestyle="--", linewidth=0.7)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.tick_params(labelsize=8.5, colors="#1E293B")
    for b, v in zip(bars, vals):
        ax3.text(v + 1.5, b.get_y() + b.get_height()/2, f"{v:.1f}%", va="center", color="#0F172A", fontsize=8.5, fontweight="bold")

    ax4 = fig.add_subplot(gs[1, :], facecolor="#FFFFFF")
    ax4.axis("off")
    ax4.set_title("ERP Pre-Ingestion Audit Log (Automatic Arithmetic Discrepancy Catch)", color="#0F172A", fontsize=10.5, fontweight="bold", loc="left", pad=6)
    tdata = [[r["inv"], r["hs"], r["skew"], r["sum_lines"], r["inv_total"], r["status"]] for r in audit_log]
    tbl = ax4.table(
        cellText=tdata,
        colLabels=["Invoice No", "HS Code", "Skew Correction", "Sum(Lines)", "Printed Total", "Audit Gate"],
        colWidths=[0.17, 0.14, 0.19, 0.15, 0.15, 0.20],
        loc="center",
        cellLoc="left",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.7)
    tbl.scale(1.0, 1.48)
    for (ri, ci), cell in tbl.get_celld().items():
        cell.set_edgecolor("#E2E8F0")
        if ri == 0:
            cell.set_facecolor("#1E293B")
            cell.set_text_props(color="#FFFFFF", fontweight="bold")
        else:
            cell.set_facecolor("#F8FAFC" if ri % 2 == 0 else "#FFFFFF")
            if ci == 5:
                ok = cell.get_text().get_text() == "ERP_READY"
                cell.set_facecolor("#DCFCE7" if ok else "#FEE2E2")
                cell.set_text_props(color="#166534" if ok else "#991B1B", fontweight="bold")

    fig.savefig(out_dir / "screenshot_ocr_parser.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return metrics


if __name__ == "__main__":
    print(json.dumps(run_benchmark(Path("docs")), indent=2))
