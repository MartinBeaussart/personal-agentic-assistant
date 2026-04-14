import re
import json
from datetime import datetime, timezone


def repair_list_json(text: str) -> dict:
        """Extract and parse JSON from text.
        
        Args:
            text (str): Text potentially containing JSON
            
        Returns:
            dict: Parsed JSON object or empty dict if parsing fails
        """
        match = re.search(r"\[.*\]", text, re.DOTALL)
        if not match:
            return []
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return []

def repair_dict_json(text: str) -> dict:
        """Extract and parse JSON from text.
        
        Args:
            text (str): Text potentially containing JSON
            
        Returns:
            dict: Parsed JSON object or empty dict if parsing fails
        """
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return {}
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return {}

def get_precise_label(dt) -> str:
    """
    Get a precise label for the given datetime.
    """
    
    now = datetime.now(timezone.utc)
    delta = now - dt

    seconds = int(delta.total_seconds())

    if seconds < 60:
        return "just now"
    elif seconds < 3600:
        return f"{seconds // 60} minutes ago"
    elif seconds < 86400:
        return f"{seconds // 3600} hours ago"
    elif seconds < 172800:
        return "yesterday"
    elif seconds < 604800:
        return f"{seconds // 86400} days ago"
    elif seconds < 2592000:
        return f"{seconds // 604800} weeks ago"
    elif seconds < 31536000:
        return f"{seconds // 2592000} months ago"
    else:
        return f"{seconds // 31536000} years ago"