from tools.order_tools import get_order


def check_delivery(order_id: str):
    order = get_order(order_id)

    if "error" in order:
        return order

    return {
        "order_id": order_id,
        "courier": order["courier"],
        "status": order["status"],
        "delay_days": order["delay_days"],
        "expected_delivery": order["expected_delivery"]
    }