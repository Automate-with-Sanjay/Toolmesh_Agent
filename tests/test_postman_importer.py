"""Tests for Postman v2.1 importer and 500-tool enterprise catalog."""

from toolmesh.config import ENTERPRISE_CATALOG_PATH, POSTMAN_COLLECTION_PATH
from toolmesh.registry.postman_importer import parse_postman_collection
from toolmesh.registry.scale_generator import generate_enterprise_catalog
from toolmesh.registry.store import ToolRegistry


def test_postman_collection_loads_55_unique_paypal_tools() -> None:
    tools = parse_postman_collection(POSTMAN_COLLECTION_PATH, service="paypal")
    assert len(tools) == 55
    ids = {t.tool_id for t in tools}
    assert len(ids) == 55
    assert "create_draft_invoice" in ids
    assert "send_invoice" in ids
    assert "get_sales_summary" in ids
    assert "list_disputes" in ids

    reg = ToolRegistry(tools)
    assert len(reg.domains()) == 8
    # Verify dynamic Pydantic schema generation works for every single endpoint
    for spec in tools:
        model = spec.build_args_model()
        assert model is not None


def test_enterprise_catalog_scales_to_500_tools() -> None:
    tools = generate_enterprise_catalog(POSTMAN_COLLECTION_PATH, target_total=500)
    assert len(tools) == 500
    reg = ToolRegistry(tools)
    assert len(reg) == 500
    assert len(reg.domains()) >= 15
    assert ENTERPRISE_CATALOG_PATH.exists()
