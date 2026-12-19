# PayPal Reporting, Sales Volume & Settlement Accounting

## Sales Volume Definitions
When reporting merchant sales performance via `get_sales_summary` or `list_transactions`:
- **Gross Sales Volume**: Sum of all completed (`status = S`) inbound payment amounts within the reporting window before fees or refunds.
- **Total Fees**: Sum of PayPal processing fees (standard domestic 2.99% + $0.49 fixed, or cross-border uplift).
- **Net Revenue**: `Gross Sales Volume - Total Fees - Refunds`.

## Large Transaction Result Handling (Blackboard Offloading)
Because `list_transactions` can return hundreds of itemized rows, ToolMesh automatically offloads large raw JSON payloads (>10 records) to the session `ArtifactStore` and provides the LLM with a structured summary plus `artifact_id` so context tokens remain bounded.
Use `export_reconciliation_csv` when generating formal month-end accounting extracts for NetSuite or ERP ingestion.
