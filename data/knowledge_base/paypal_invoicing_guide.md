# PayPal Invoicing Lifecycle & Best Practices

## Two-Step Invoice Creation and Dispatch
PayPal Invoicing v2 follows an explicit two-step workflow for safety and auditability:
1. **Create Draft (`create_draft_invoice`)**: Generates an immutable `invoice_id` (e.g., `INV-1006`) in `DRAFT` state with recipient email, line items, currency, and memo. No email is dispatched to the customer yet.
2. **Send Invoice (`send_invoice`)**: Transitions the invoice from `DRAFT` to `SENT` and emails a hosted payment link to the recipient. Because sending an invoice initiates a financial billing event, ToolMesh classifies `send_invoice` as `WRITE_FINANCIAL` and requires Human-in-the-Loop confirmation in strict mode.

## Reminders, Partial Payments, and Cancellation
- Unpaid `SENT` invoices can receive follow-ups via `send_invoice_reminder`.
- Offline payments (wire transfer, check, cash) can be reconciled with `record_invoice_payment`.
- Only `SENT` invoices without completed payments may be voided via `cancel_sent_invoice`.
- Always supply a unique `X-Idempotency-Key` when retrying invoice creation or dispatch to prevent duplicate customer bills.
