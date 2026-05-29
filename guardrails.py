def check_topic_boundary(intent: str, is_on_topic: bool, current_off_topic_count: int, off_topic_limit: int, redirect_message: str, transfer_message: str) -> tuple[bool, str | None, int]:
    """
    Evaluates if a user's query is within the configurable topic boundary.
    Returns:
        is_allowed (bool): True if on-topic, False if off-topic.
        message (str | None): The exact redirection message to speak if off-topic.
        new_count (int): The updated consecutive off-topic counter.
    """
    if intent == "off_topic" or not is_on_topic:
        new_count = current_off_topic_count + 1
        if new_count >= off_topic_limit:
            return False, transfer_message, new_count
        else:
            return False, redirect_message, new_count
    
    return True, None, 0
