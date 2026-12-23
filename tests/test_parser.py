import unittest
from src.doc_sim import render_invoice_scan
from src.parser import parse_invoice_document


class TestInvoiceParser(unittest.TestCase):
    def test_clean_invoice_passes_audit(self):
        scan, text, gt = render_invoice_scan(seed=11, skew_deg=2.5)
        parsed, _ = parse_invoice_document(scan, text)
        self.assertEqual(parsed.invoice_no, gt["invoice_no"])
        self.assertEqual(parsed.audit_status, "ERP_READY")

    def test_corrupted_total_flagged(self):
        scan, text, _ = render_invoice_scan(seed=14, skew_deg=-3.0)  # seed % 7 == 0 injects mismatch
        parsed, _ = parse_invoice_document(scan, text)
        self.assertEqual(parsed.audit_status, "FLAG_TOTAL_MISMATCH")


if __name__ == "__main__":
    unittest.main()
