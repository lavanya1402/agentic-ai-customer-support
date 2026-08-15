AUTO_REFUND_LIMIT = 50000


def process_refund(order_id: str, amount: float):
    if amount > AUTO_REFUND_LIMIT:
        return {
            "order_id": order_id,
            "status": "Human Approval Required",
            "amount": amount,
            "reason": f"Refund exceeds automatic approval limit of ₹{AUTO_REFUND_LIMIT:,}"
        }

    return {
        "order_id": order_id,
        "status": "Refund Initiated",
        "amount": amount
    }