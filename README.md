# trade-doc-ocr-parser

OpenCV document deskewing, morphological table-ROI segmentation, and ERP arithmetic cross-check parser for B2B commercial invoices and packing lists.

![OCR Parser Output](docs/screenshot_ocr_parser.png)

## Why This Exists
Export merchandising teams receive skewed PDF scans of commercial invoices and packing lists. Raw OCR routinely confuses `0`/`O` in invoice numbers or misreads a single digit in a grand total—errors that cause L/C bank discrepancies if pushed straight into an ERP. This pipeline corrects scan skew, isolates line-item tables, normalizes OCR character confusions, and blocks ingestion whenever `sum(line_totals) != printed_total` or `gross_weight <= net_weight`.

## Measured Benchmark (35 Scanned Commercial Invoices, -6.5° to +6.5° Skew)
| Metric | Measured Result |
| :--- | ---: |
| Skew Correction MAE | **0.15°** |
| Table ROI Detection Recall | **100.0%** |
| Invoice No. & HS Code Extraction | **100.0%** |
| Arithmetic Mismatch Catch Rate | **100.0%** |

## Quickstart
```bash
pip install -r requirements.txt
PYTHONPATH=. python -m unittest discover -s tests -v
PYTHONPATH=. python src/evaluate.py
```
