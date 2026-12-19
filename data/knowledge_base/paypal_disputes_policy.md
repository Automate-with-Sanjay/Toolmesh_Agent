# PayPal Disputes, Chargebacks & Seller Protection Policy

## Dispute States and SLAs
PayPal disputes progress through four primary lifecycle states:
- `OPEN` / `WAITING_FOR_SELLER_RESPONSE`: Seller action is required within **10 calendar days** of dispute creation. Missing the SLA results in automatic loss of funds.
- `UNDER_REVIEW`: Evidence has been submitted and PayPal's adjudication team is reviewing the claim.
- `RESOLVED`: Final outcome reached (`RESOLVED_BUYER_FAVOUR` or `RESOLVED_SELLER_FAVOUR`).

## Contesting vs. Accepting Claims
- To contest an Item Not Received (`MERCHANDISE_OR_SERVICE_NOT_RECEIVED`) dispute, call `provide_dispute_evidence` with `PROOF_OF_FULFILLMENT` and a valid carrier tracking number showing delivery.
- For low-value disputes or verified fulfillment failures, merchants may call `accept_dispute_claim` (a `WRITE_FINANCIAL` operation that issues an immediate refund).
- Closed disputes lost by the merchant may be appealed within **10 days** using `appeal_dispute` if new tracking or refund evidence is available.
