import re

def clean_text(text: str) -> str:
    """
    Cleans short texts by lowercasing, stripping URLs/mentions,
    removing extra whitespace, and keeping basic punctuation (!, ?).
    """
    if not isinstance(text, str):
        return ""
    
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    
    # Remove mentions
    text = re.sub(r'@\w+', '', text)
    
    # Remove hashtags (optional, but requested simple text processing)
    # text = re.sub(r'#\w+', '', text) # Keeping hashtags text could be useful
    
    # Remove punctuation except ! and ?
    # Replaces everything that is not a word character, whitespace, !, or ? with space
    text = re.sub(r'[^\w\s!\?]', ' ', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text
