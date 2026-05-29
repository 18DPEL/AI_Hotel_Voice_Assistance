import json
from pathlib import Path

SETTINGS_FILE = Path(__file__).parent / "settings.json"

DEFAULT_INTENTS = [
    {"name": "greeting", "description": "The user is saying hello or asking how are you."},
    {"name": "goodbye", "description": "The user wants to end the conversation."},
    {"name": "hotel_knowledge", "description": "The user is asking about hotel policies, company name, seal coating, about payment methods amenities, location, dining, or general facts."},
    {"name": "hospital_knowledge", "description": "The user is asking about hospital services, facility, doctors, appointment name, about payment methods, location, or general facts."},
    {"name": "room_inquiry", "description": "The user wants to check room availability, capacity, or pricing."},
    {"name": "hospital_inquiry", "description": "The user wants to check hospital availability, capacity, or pricing."},
    {"name": "supportteam|talk|to|human|support_transfer|support_team", "description": "The user explicitly asks to speak to a human or customer support."},
    {"name": "off_topic", "description": "The user is asking about topics completely unrelated to the hotel (e.g., weather, history, coding)."}
]
SYSTEM_INTENT_NAMES = {
    "greeting",
    "goodbye",
    "supportteam|talk|to|human|support_transfer|support_team",
    "off_topic"
}

def load_intents() -> list[dict]:
    """Loads custom intents from settings.json, falling back to default intents."""
    if SETTINGS_FILE.exists():
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if "custom_intents" in data:
                    return data["custom_intents"]
        except Exception:
            pass
    return DEFAULT_INTENTS

def get_active_intents() -> list[str]:
    """Returns a list of all active intent names."""
    intents = load_intents()
    return [i["name"] for i in intents]

def get_intent_descriptions() -> str:
    """Returns a description string of all available intents for the LLM prompt."""
    intents = load_intents()
    return "\n".join([f"- {i['name']}: {i['description']}" for i in intents])

# Compatibility proxy class for legacy references
class UserIntentProxy:
    def __getattr__(self, name):
        # Fallback to names of default intents
        for item in DEFAULT_INTENTS:
            if item["name"].upper().replace("|", "_") == name:
                return item["name"]
        raise AttributeError(name)

UserIntent = UserIntentProxy()
