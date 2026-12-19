# PayPal API Error Codes, Rate Limits & Webhooks

## Common Error Codes & Recovery
- `429 RATE_LIMIT_REACHED`: Transient throttling. ToolMesh applies exponential backoff with jitter (`0.25s -> 0.5s -> 1.0s`) and opens a per-service circuit breaker after repeated consecutive failures.
- `422 UNPROCESSABLE_ENTITY` / Schema Validation Error: Missing or malformed field (e.g., invalid currency or missing `invoice_id`). ToolMesh intercepts schema errors via Pydantic v2 pre-validation and triggers a self-healing reflection retry.
- `409 DUPLICATE_REQUEST_ID`: Triggered when an idempotency key is reused with different parameters.

## Webhook Security
Always verify inbound webhook payloads using `verify_webhook_signature` with the `webhook_id` and `PAYPAL-TRANSMISSION-ID` header before triggering downstream ERP or CRM automations.
