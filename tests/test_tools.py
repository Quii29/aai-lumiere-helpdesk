"""Offline unit tests for mock JSON datasets and read-only lookup tools."""

from lumiere.tools import (
    READ_ONLY_TOOLS,
    TOOLS_BY_NAME,
    check_inventory,
    lookup_order,
)


def test_tool_registry_contains_only_read_only_tools() -> None:
    names = {tool.name for tool in READ_ONLY_TOOLS}
    assert names == {"lookup_order", "check_inventory"}
    assert set(TOOLS_BY_NAME.keys()) == names


def test_lookup_order_by_order_id_case_insensitive() -> None:
    result = lookup_order.invoke({"order_id": "  lum-1002 "})

    assert result["found"] is True
    assert result["count"] == 1
    assert result["orders"][0]["order_id"] == "LUM-1002"
    assert result["orders"][0]["status"] == "shipping"
    assert result["orders"][0]["carrier"] == "Giao Hàng Nhanh"


def test_lookup_order_by_order_id_and_international_phone() -> None:
    result = lookup_order.invoke({"order_id": "LUM-1002", "phone": "+84 909 123 456"})

    assert result["found"] is True
    assert result["orders"][0]["order_id"] == "LUM-1002"


def test_lookup_order_phone_mismatch_rejected() -> None:
    result = lookup_order.invoke({"order_id": "LUM-1002", "phone": "0911111111"})

    assert result["found"] is False
    assert result["error"] == "phone_mismatch"


def test_lookup_order_multiple_orders_by_phone() -> None:
    result = lookup_order.invoke({"phone": "0909-123-456"})

    assert result["found"] is True
    assert result["count"] == 2
    ids = {order["order_id"] for order in result["orders"]}
    assert ids == {"LUM-1002", "LUM-1004"}


def test_lookup_order_not_found_and_missing_identifier() -> None:
    not_found = lookup_order.invoke({"order_id": "LUM-9999"})
    assert not_found["found"] is False
    assert not_found["error"] == "not_found"

    missing = lookup_order.invoke({})
    assert missing["found"] is False
    assert missing["error"] == "missing_identifier"


def test_check_inventory_by_sku() -> None:
    result = check_inventory.invoke({"query": "lum-shoe-01"})

    assert result["found"] is True
    assert result["count"] == 1
    assert result["products"][0]["sku"] == "LUM-SHOE-01"
    assert result["products"][0]["in_stock"] is True


def test_check_inventory_out_of_stock_returns_alternatives() -> None:
    result = check_inventory.invoke(
        {"query": "đôi Sneaker Lumière Blanc", "size": "42", "color": "trắng"}
    )

    assert result["found"] is True
    product = result["products"][0]
    assert product["sku"] == "LUM-SHOE-01"
    assert product["in_stock"] is False
    assert product["matched_variants"] == [{"size": "42", "color": "Trắng", "stock": 0}]
    assert len(product["available_alternatives"]) >= 3
    assert all(item["stock"] > 0 for item in product["available_alternatives"])


def test_check_inventory_bilingual_color_aliases() -> None:
    white_res = check_inventory.invoke(
        {"query": "Sneaker Lumière Blanc", "size": "41", "color": "white"}
    )
    blanc_res = check_inventory.invoke(
        {"query": "Sneaker Lumière Blanc", "size": "41", "color": "Blanc"}
    )

    assert white_res["products"][0]["in_stock"] is True
    assert blanc_res["products"][0]["in_stock"] is True
    assert white_res["products"][0]["matched_variants"][0]["stock"] == 4


def test_check_inventory_linen_shirt_in_stock() -> None:
    result = check_inventory.invoke({"query": "Áo sơ mi Linen Crème", "size": "m"})

    assert result["found"] is True
    product = result["products"][0]
    assert product["sku"] == "LUM-TOP-01"
    assert product["in_stock"] is True
    assert product["matched_variants"] == [
        {"size": "M", "color": "Kem", "stock": 8},
        {"size": "M", "color": "Trắng", "stock": 0},
    ]


def test_check_inventory_not_found_and_missing_query() -> None:
    not_found = check_inventory.invoke({"query": "Túi xách da cá sấu"})
    assert not_found["found"] is False
    assert not_found["error"] == "not_found"

    missing = check_inventory.invoke({"query": "   "})
    assert missing["found"] is False
    assert missing["error"] == "missing_query"


def test_tools_strip_common_prefixes_from_inputs() -> None:
    order_res = lookup_order.invoke({"order_id": "#lum-1002"})
    assert order_res["found"] is True
    assert order_res["orders"][0]["order_id"] == "LUM-1002"

    inv_res = check_inventory.invoke(
        {"query": "Sneaker Lumière Blanc", "size": "size 41", "color": "màu trắng"}
    )
    assert inv_res["found"] is True
    assert inv_res["products"][0]["in_stock"] is True
    assert inv_res["products"][0]["matched_variants"][0]["size"] == "41"
