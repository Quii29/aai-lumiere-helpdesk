"""Read-only lookup tools operating on mock JSON order and inventory data."""

import json
from pathlib import Path
import re
from typing import Any
import unicodedata

from langchain_core.tools import tool

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

_COLOR_ALIASES: dict[str, str] = {
    "white": "white",
    "trang": "white",
    "blanc": "white",
    "black": "black",
    "den": "black",
    "noir": "black",
    "cream": "cream",
    "kem": "cream",
    "creme": "cream",
    "grey": "grey",
    "gray": "grey",
    "xam": "grey",
    "gris": "grey",
    "navy": "navy",
    "xanh navy": "navy",
    "marine": "navy",
    "brown": "brown",
    "nau": "brown",
    "ivory": "ivory",
    "trang nga": "ivory",
    "ivoire": "ivory",
    "charcoal": "charcoal",
    "than": "charcoal",
}

_STOP_TOKENS = {
    "doi",
    "chiec",
    "cai",
    "san",
    "pham",
    "mau",
    "size",
    "pair",
    "item",
    "product",
}


def _load_json(filename: str) -> list[dict[str, Any]]:
    """Load a JSON list dataset from the repository data directory."""
    path = DATA_DIR / filename
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array in {path}")
    return data


def _normalize_text(text: str) -> str:
    """Fold Vietnamese/French accents, lowercase, and collapse whitespace."""
    replaced = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFKD", replaced)
    ascii_text = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", ascii_text).strip().lower()


def _normalize_phone(phone: str) -> str:
    """Normalize phone numbers to local digit format for comparison."""
    digits = re.sub(r"\D", "", phone)
    if digits.startswith("84") and len(digits) >= 11:
        return f"0{digits[2:]}"
    return digits


def _normalize_color(color: str) -> str:
    """Map Vietnamese, English, and French color names to a canonical token."""
    normalized = _normalize_text(color)
    normalized = re.sub(r"^(?:mau|color)\s+", "", normalized)
    return _COLOR_ALIASES.get(normalized, normalized)


def _format_order_summary(order: dict[str, Any]) -> dict[str, Any]:
    """Return a compact, model-friendly summary of an order record."""
    return {
        "order_id": order["order_id"],
        "customer_name": order["customer_name"],
        "status": order["status"],
        "carrier": order.get("carrier"),
        "estimated_delivery": order.get("estimated_delivery"),
        "updated_at": order.get("updated_at"),
        "total_vnd": order["total_vnd"],
        "items": order["items"],
    }


@tool
def lookup_order(
    order_id: str | None = None,
    phone: str | None = None,
) -> dict[str, Any]:
    """Look up customer orders by `order_id` and/or `phone` from mock JSON data."""
    cleaned_id = (
        order_id.strip().lstrip("#").strip().upper()
        if order_id and order_id.strip().lstrip("#").strip()
        else None
    )
    cleaned_phone = _normalize_phone(phone) if phone and phone.strip() else None

    if not cleaned_id and not cleaned_phone:
        return {
            "found": False,
            "error": "missing_identifier",
            "message": "Provide at least an order_id or phone number before calling lookup_order.",
        }

    orders = _load_json("orders.json")

    if cleaned_id:
        matched = [
            order
            for order in orders
            if str(order.get("order_id", "")).strip().upper() == cleaned_id
        ]
        if not matched:
            return {
                "found": False,
                "error": "not_found",
                "message": (
                    "No matching order found. Do not retry with the same parameters; "
                    "ask the customer to verify the order ID or phone number."
                ),
            }
        order = matched[0]
        if cleaned_phone and _normalize_phone(str(order.get("phone", ""))) != cleaned_phone:
            return {
                "found": False,
                "error": "phone_mismatch",
                "message": (
                    "Order ID exists, but the provided phone number does not match the order record. "
                    "Do not retry with the same parameters; ask the customer to verify their details."
                ),
            }
        return {
            "found": True,
            "count": 1,
            "orders": [_format_order_summary(order)],
        }

    matched_by_phone = [
        _format_order_summary(order)
        for order in orders
        if _normalize_phone(str(order.get("phone", ""))) == cleaned_phone
    ]
    if not matched_by_phone:
        return {
            "found": False,
            "error": "not_found",
            "message": (
                "No matching order found. Do not retry with the same parameters; "
                "ask the customer to verify the order ID or phone number."
            ),
        }

    return {
        "found": True,
        "count": len(matched_by_phone),
        "orders": matched_by_phone,
    }


def _match_products(
    products: list[dict[str, Any]], query: str
) -> list[dict[str, Any]]:
    """Match catalog products by exact SKU, substring, or meaningful query tokens."""
    cleaned_sku = query.strip().upper()
    sku_matches = [
        item for item in products if str(item.get("sku", "")).strip().upper() == cleaned_sku
    ]
    if sku_matches:
        return sku_matches

    norm_query = _normalize_text(query)
    substring_matches = [
        item
        for item in products
        if norm_query in _normalize_text(item["name"])
        or _normalize_text(item["name"]) in norm_query
    ]
    if substring_matches:
        return substring_matches

    tokens = [
        token
        for token in re.findall(r"[a-z0-9-]+", norm_query)
        if token not in _STOP_TOKENS
    ]
    if not tokens:
        return []

    scored: list[tuple[int, dict[str, Any]]] = []
    for item in products:
        haystack = f"{_normalize_text(item['name'])} {_normalize_text(item['sku'])}"
        hits = sum(1 for token in tokens if token in haystack)
        if hits == len(tokens):
            scored.append((hits, item))

    if scored:
        return [item for _, item in scored]

    # Fall back to partial token overlap when at least 2 meaningful tokens match.
    partial = []
    for item in products:
        haystack = f"{_normalize_text(item['name'])} {_normalize_text(item['sku'])}"
        hits = sum(1 for token in tokens if token in haystack)
        if hits >= 2:
            partial.append((hits, item))
    partial.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in partial]


@tool
def check_inventory(
    query: str,
    size: str | None = None,
    color: str | None = None,
) -> dict[str, Any]:
    """Check product stock availability by product name or SKU, with optional size and color filters."""
    if not query or not query.strip():
        return {
            "found": False,
            "error": "missing_query",
            "message": "Provide a product name or SKU before calling check_inventory.",
        }

    catalog = _load_json("inventory.json")
    matched_products = _match_products(catalog, query)
    if not matched_products:
        return {
            "found": False,
            "error": "not_found",
            "message": (
                "No matching product found in catalog. Do not retry with the same query; "
                "ask the customer to clarify the product name or SKU."
            ),
        }

    raw_size = re.sub(r"^size\s+", "", size.strip(), flags=re.IGNORECASE).strip() if size else ""
    target_size = raw_size.upper() if raw_size else None
    target_color = _normalize_color(color) if color and color.strip() else None

    results: list[dict[str, Any]] = []
    for product in matched_products:
        variants = product.get("variants", [])
        filtered = [
            variant
            for variant in variants
            if (target_size is None or str(variant["size"]).strip().upper() == target_size)
            and (
                target_color is None
                or _normalize_color(str(variant["color"])) == target_color
            )
        ]

        in_stock = any(int(variant["stock"]) > 0 for variant in filtered)
        entry: dict[str, Any] = {
            "sku": product["sku"],
            "name": product["name"],
            "price_vnd": product["price_vnd"],
            "in_stock": in_stock,
            "matched_variants": filtered,
        }

        if (target_size is not None or target_color is not None) and not in_stock:
            entry["available_alternatives"] = [
                variant for variant in variants if int(variant["stock"]) > 0
            ]

        results.append(entry)

    return {
        "found": True,
        "count": len(results),
        "products": results,
    }


READ_ONLY_TOOLS = [lookup_order, check_inventory]
TOOLS_BY_NAME = {tool_item.name: tool_item for tool_item in READ_ONLY_TOOLS}
