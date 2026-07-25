"""
Dialogue memory module for EnterpriseIQ.

Manages conversational history for multi-turn chat sessions. Uses an in-memory dictionary
store as a placeholder (PostgreSQL integration is scheduled for Week 5).
"""

from typing import Dict, List

# Expose a module-level store for sessions
_session_store: Dict[str, List[dict]] = {}


def get_chat_history(session_id: str) -> List[dict]:
    """
    Retrieves the chat history for a given session ID, limited to the last 10 messages.
    
    Args:
        session_id: Unique string identifying the active user session.
        
    Returns:
        A list of chat messages, where each message is structured as:
        {"role": "user" or "assistant", "content": "text"}. Returns an empty list
        if the session does not exist.
    """
    if session_id not in _session_store:
        return []
        
    # Return the last 10 messages to avoid context window bloating
    return _session_store[session_id][-10:]


def save_message(session_id: str, role: str, content: str) -> None:
    """
    Saves a single dialogue message to the session's history.
    
    Args:
        session_id: Unique string identifying the active user session.
        role: The sender of the message ("user" or "assistant").
        content: The text content of the message.
        
    Raises:
        ValueError: If the role is not "user" or "assistant".
    """
    normalized_role = role.lower().strip()
    if normalized_role not in ("user", "assistant"):
        raise ValueError(
            f"Invalid message role '{role}'. Message role must be 'user' or 'assistant'."
        )
        
    if session_id not in _session_store:
        _session_store[session_id] = []
        
    _session_store[session_id].append({
        "role": normalized_role,
        "content": content
    })


def clear_session(session_id: str) -> None:
    """
    Removes all message history associated with a session ID.
    
    Args:
        session_id: Unique string identifying the session to purge.
    """
    if session_id in _session_store:
        del _session_store[session_id]
