"""Generates realistic multi-service enterprise tool catalogs (500 to 5,000+ tools)."""

from __future__ import annotations

import json
from pathlib import Path

from .models import ParamField, RiskTier, ToolSpec
from .postman_importer import parse_postman_collection

# Service blueprints: (service, domain, verbs, nouns, base_endpoint, risk_hint)
_ENTERPRISE_BLUEPRINTS: list[tuple[str, str, list[str], list[str], str]] = [
    (
        "stripe",
        "stripe.payments",
        ["create", "retrieve", "confirm", "capture", "cancel", "list", "refund", "update"],
        ["payment_intent", "charge", "setup_intent", "payment_method", "mandate", "checkout_session", "payout", "balance_txn", "transfer"],
        "/v1",
    ),
    (
        "stripe",
        "stripe.billing",
        ["create", "retrieve", "update", "list", "finalize", "void", "pay", "preview"],
        ["invoice", "subscription", "credit_note", "coupon", "promotion_code", "usage_record", "quote", "tax_rate", "customer_portal"],
        "/v1/billing",
    ),
    (
        "salesforce_crm",
        "salesforce_crm.pipeline",
        ["create", "get", "update", "search", "list", "assign", "convert", "archive"],
        ["lead", "opportunity", "account", "contact", "deal_stage", "forecast", "campaign", "activity_log", "contract", "territory"],
        "/services/data/v59.0/sobjects",
    ),
    (
        "netsuite_erp",
        "netsuite_erp.accounting",
        ["create", "get", "post", "list", "approve", "reconcile", "export", "void"],
        ["journal_entry", "vendor_bill", "purchase_order", "expense_report", "cost_center", "ledger_account", "tax_schedule", "asset_depreciation", "budget_line", "ar_aging"],
        "/services/rest/record/v1",
    ),
    (
        "datazoic_prism",
        "datazoic_prism.capital_markets",
        ["query", "compute", "screen", "backtest", "get", "rank", "alert", "export"],
        ["portfolio_exposure", "alpha_signal", "lp_commitment", "deal_flow_pipeline", "fund_nav", "sector_attribution", "earnings_sentiment", "counterparty_risk", "client_briefing"],
        "/api/v2/prism",
    ),
    (
        "servicenow_jira",
        "servicenow_jira.operations",
        ["create", "get", "update", "assign", "escalate", "resolve", "list", "comment"],
        ["incident", "change_request", "jira_issue", "sprint_backlog", "sla_breach", "approval_task", "runbook_execution", "postmortem", "oncall_schedule"],
        "/api/now/v2",
    ),
    (
        "compliance_comms",
        "compliance_comms.governance",
        ["run", "get", "verify", "send", "list", "export", "flag", "audit"],
        ["kyc_screening", "aml_sanctions_check", "sar_filing", "slack_alert", "email_digest", "pagerduty_trigger", "gdpr_erasure", "soc2_evidence", "policy_attestation"],
        "/api/v1/governance",
    ),
]


def _risk_for_verb(service: str, verb: str, noun: str) -> RiskTier:
    if verb in ("get", "retrieve", "list", "search", "query", "preview", "verify", "screen", "compute", "rank", "backtest"):
        return "READ"
    if service in ("stripe", "netsuite_erp") and verb in ("refund", "capture", "pay", "post", "void", "approve", "create"):
        if any(k in noun for k in ("payment", "charge", "payout", "refund", "transfer", "bill", "journal", "invoice")):
            return "WRITE_FINANCIAL"
    return "WRITE_SAFE"


def _method_for_verb(verb: str) -> str:
    if verb in ("get", "retrieve", "list", "search", "query", "preview", "verify", "screen", "compute", "rank", "backtest"):
        return "GET"
    if verb in ("update", "assign", "escalate"):
        return "PATCH"
    if verb in ("void", "cancel"):
        return "POST"
    return "POST"


def _params_for_tool(verb: str, noun: str) -> list[ParamField]:
    params: list[ParamField] = []
    if verb in ("get", "retrieve", "update", "confirm", "capture", "cancel", "refund", "finalize", "void", "pay", "approve", "resolve", "escalate"):
        params.append(
            ParamField(
                name=f"{noun}_id",
                type="string",
                required=True,
                description=f"Unique identifier of the {noun.replace('_', ' ')}",
                example=f"{noun[:3].upper()}-1042",
            )
        )
    if verb in ("list", "search", "query", "screen", "export"):
        params.extend([
            ParamField(name="query_filter", type="string", required=False, description=f"Filter expression for {noun.replace('_', ' ')}"),
            ParamField(name="start_date", type="string", required=False, description="ISO-8601 start date (YYYY-MM-DD)"),
            ParamField(name="end_date", type="string", required=False, description="ISO-8601 end date (YYYY-MM-DD)"),
            ParamField(name="limit", type="integer", required=False, default=25, description="Max records to return"),
        ])
    if verb in ("create", "send", "post"):
        params.append(
            ParamField(
                name="payload",
                type="object",
                required=True,
                description=f"Structured data payload for {verb} {noun.replace('_', ' ')}",
            )
        )
    if verb == "refund" or "amount" in noun or "invoice" in noun or "payment" in noun:
        params.append(
            ParamField(name="amount", type="number", required=False, description="Monetary amount in account currency")
        )
    if not params:
        params.append(ParamField(name="target_id", type="string", required=False, description="Target resource identifier"))
    return params


def generate_enterprise_catalog(
    postman_path: Path | str,
    target_total: int = 500,
    output_path: Path | str | None = None,
) -> list[ToolSpec]:
    """Combine the authentic 55 PayPal tools with generated multi-service enterprise tools."""
    paypal_tools = parse_postman_collection(postman_path, service="paypal")
    catalog: list[ToolSpec] = list(paypal_tools)
    seen_ids = {t.tool_id for t in catalog}

    # Round-robin across all blueprints so every enterprise service/domain is evenly represented at N=500
    tier = 1
    while len(catalog) < target_total:
        added_this_round = False
        max_nouns = max(len(b[3]) for b in _ENTERPRISE_BLUEPRINTS)
        for noun_idx in range(max_nouns):
            for service, domain, verbs, nouns, base_ep in _ENTERPRISE_BLUEPRINTS:
                if noun_idx >= len(nouns):
                    continue
                noun = nouns[noun_idx]
                for verb in verbs:
                    if len(catalog) >= target_total:
                        break
                    suffix = "" if tier == 1 else f"_v{tier}"
                    tool_id = f"{service}_{verb}_{noun}{suffix}"
                    if tool_id in seen_ids:
                        continue
                    seen_ids.add(tool_id)
                    added_this_round = True

                    human_noun = noun.replace("_", " ")
                    human_service = service.replace("_", " ").title()
                    method = _method_for_verb(verb)
                    risk = _risk_for_verb(service, verb, noun)

                    spec = ToolSpec(
                        tool_id=tool_id,
                        display_name=f"{human_service}: {verb.title()} {human_noun.title()}{suffix}",
                        service=service,
                        domain=domain,
                        http_method=method,  # type: ignore[arg-type]
                        endpoint=f"{base_ep}/{noun}s/{verb}",
                        description=(
                            f"{verb.capitalize()} {human_noun} records in {human_service} "
                            f"({domain} domain)."
                        ),
                        parameters=_params_for_tool(verb, noun),
                        risk_tier=risk,
                        latency_tier="medium" if verb in ("backtest", "export", "reconcile") else "fast",
                        dependencies=[],
                        tags=[service, domain.split(".")[-1], verb, noun],
                        examples=[
                            f"{verb.capitalize()} {human_noun} in {human_service}",
                            f"Use {service} to {verb} {human_noun}",
                        ],
                    )
                    catalog.append(spec)
                if len(catalog) >= target_total:
                    break
            if len(catalog) >= target_total:
                break
        if not added_this_round or len(catalog) >= target_total:
            tier += 1

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps([t.model_dump() for t in catalog], indent=2),
            encoding="utf-8",
        )
    return catalog
