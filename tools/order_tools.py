import json
from pathlib import Path


def get_order(order_id: str):
    data_path = Path(__file__).parent.parent / "data" / "orders.json"

    with open(data_path, "r", encoding="utf-8") as file:
        orders = json.load(file)

    return orders.get(
        order_id,
        {"error": f"Order {order_id} not found"}
    )