import re

def clean_text(text: str) -> str:
    """Cleans up raw extracted text by removing duplicate spaces and weird characters."""
    # Replace multiple spaces with a single space
    text = re.sub(r'[ \t]+', ' ', text)
    # Replace multiple newlines with a double newline to preserve paragraph separation
    text = re.sub(r'\n\s*\n+', '\n\n', text)
    return text.strip()

def format_prompt(template: str, **kwargs) -> str:
    """Formats a text template with the given key-value pairs."""
    try:
        return template.format(**kwargs)
    except KeyError as e:
        raise ValueError(f"Missing key in prompt formatting: {e}")