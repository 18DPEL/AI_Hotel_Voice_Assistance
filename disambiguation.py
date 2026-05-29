import logging

logger = logging.getLogger(__name__)

# Domain-specific disambiguation dictionary configurable per vertical.
DISAMBIGUATION_DICT = {
    "hotel": {
        "hotel_knowledge": "Did you mean to ask about our hotel policies, amenities, or location?",
        "room_inquiry": "Are you looking to check room availability, capacity, or room prices?",
        "support_transfer": "Would you like me to connect you to a human agent?",
        "greeting": "Hello! Could you please clarify what you need help with?",
        "default": "I didn't quite catch that. Could you please clarify what you need help with?"
    },
    "default": {
        "hotel_knowledge": "Did you mean to ask about general facts or information?",
        "room_inquiry": "Are you inquiring about our specific services or products?",
        "support_transfer": "Would you like me to transfer you to support?",
        "greeting": "Hello! Could you please clarify your request?",
        "default": "I didn't quite catch that. Could you please clarify?"
    }
}

def get_clarification_message(predicted_intent: str, confidence: float, vertical: str = "hotel", threshold: float = 0.70) -> str | None:
    """
    Detects ambiguous voice queries based on intent classification confidence.
    Returns a clarification question if the confidence is below the threshold.
    Otherwise, returns None.
    """
    if confidence >= threshold:
        return None
        
    logger.info(f"[Disambiguation] Low confidence ({confidence}) for intent '{predicted_intent}'. Triggering clarification.")
    
    vertical_dict = DISAMBIGUATION_DICT.get(vertical, DISAMBIGUATION_DICT["default"])
    return vertical_dict.get(predicted_intent, vertical_dict["default"])
