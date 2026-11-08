"""Tests for the business tools the agents call. No LLM or API key needed."""
from tools.delivery_tools import check_delivery
from tools.order_tools import get_order
from tools.policy_tools import check_refund_policy
from tools.refund_tools import AUTO_REFUND_LIMIT, process_refund


def test_known_order_is_found():
    order = get_order("ORD-1042")
    assert order["status"] == "Delayed"
    assert order["delay_days"] == 8


def test_unknown_order_returns_error():
    assert "error" in get_order("ORD-9999")


def test_delivery_status_for_unknown_order_passes_error_through():
    assert "error" in check_delivery("ORD-9999")


def test_delivery_status_fields():
    status = check_delivery("ORD-1042")
    assert set(status) == {"order_id", "courier", "status", "delay_days", "expected_delivery"}


def test_refund_policy_threshold_is_seven_days():
    assert check_refund_policy(7)["eligible"] is True
    assert check_refund_policy(6)["eligible"] is False


def test_small_refund_is_automatic():
    assert process_refund("ORD-1043", AUTO_REFUND_LIMIT)["status"] == "Refund Initiated"


def test_large_refund_needs_human_approval():
    result = process_refund("ORD-1042", AUTO_REFUND_LIMIT + 1)
    assert result["status"] == "Human Approval Required"
