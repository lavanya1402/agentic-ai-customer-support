def check_refund_policy(delay_days: int):
    if delay_days >= 7:
        return {
            "eligible": True,
            "options": ["Refund", "Replacement"],
            "reason": "Orders delayed by 7 or more days qualify for refund or replacement."
        }

    return {
        "eligible": False,
        "options": ["Wait for delivery"],
        "reason": "Refund eligibility begins after a delay of 7 days."
    }