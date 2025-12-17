"""Load knowledge base from JSON file."""
import json
from pathlib import Path
from typing import List
from dataclasses import dataclass


@dataclass
class KBEntry:
    """Represents a single entry from the knowledge base."""
    id: str
    verse_number: int
    line_number: str
    text_sanskrit: str
    text_transliteration: str
    meaning_simple_en: str
    meaning_detailed_en: str
    keywords: List[str]
    context_story_en: str
    story_seed_en: str
    image_prompt_en: str
    emotion: List[str]
    narration_prompt: str
    tags: List[str]
    
    def to_text_for_embedding(self) -> str:
        """Concatenate relevant fields for embedding."""
        parts = [
            self.text_sanskrit,
            self.text_transliteration,
            self.meaning_simple_en,
            self.meaning_detailed_en,
            " ".join(self.tags)
        ]
        return " ".join(parts)


def load_kb(kb_path: Path) -> List[KBEntry]:
    """
    Load knowledge base from JSON Lines file (handles multi-line JSON objects).
    
    Args:
        kb_path: Path to the kb.json file
        
    Returns:
        List of KBEntry objects
        
    Raises:
        FileNotFoundError: If kb.json doesn't exist
        ValueError: If JSON parsing fails
    """
    if not kb_path.exists():
        raise FileNotFoundError(f"Knowledge base file not found: {kb_path}")
    
    entries = []
    try:
        with open(kb_path, 'r', encoding='utf-8') as f:
            content = f.read()
            
            # Split by '}\n{' or '}\n\n{' pattern to separate JSON objects
            # Handle both cases: objects separated by newline or double newline
            import re
            # Split on '}' followed by optional whitespace and '{'
            parts = re.split(r'}\s*\n\s*{', content)
            
            # Process each part
            for obj_num, json_str in enumerate(parts, 1):
                # Add back the braces if needed
                if obj_num == 1:
                    # First object - ensure it starts with {
                    if not json_str.strip().startswith('{'):
                        continue
                else:
                    # Subsequent objects - add { at the start
                    json_str = '{' + json_str
                
                # Ensure last object ends with }
                if obj_num == len(parts):
                    if not json_str.strip().endswith('}'):
                        json_str = json_str + '}'
                else:
                    # Not the last object - ensure it ends with }
                    if not json_str.strip().endswith('}'):
                        json_str = json_str + '}'
                
                json_str = json_str.strip()
                if not json_str:
                    continue
                
                try:
                    data = json.loads(json_str)
                    if not isinstance(data, dict):
                        print(f"Warning: Object {obj_num} is not a dictionary, skipping")
                        continue
                    
                    entry = KBEntry(
                        id=data.get("id", ""),
                        verse_number=data.get("verse_number", 0),
                        line_number=data.get("line_number", ""),
                        text_sanskrit=data.get("text_sanskrit", ""),
                        text_transliteration=data.get("text_transliteration", ""),
                        meaning_simple_en=data.get("meaning_simple_en", ""),
                        meaning_detailed_en=data.get("meaning_detailed_en", ""),
                        keywords=data.get("keywords", []),
                        context_story_en=data.get("context_story_en", ""),
                        story_seed_en=data.get("story_seed_en", ""),
                        image_prompt_en=data.get("image_prompt_en", ""),
                        emotion=data.get("emotion", []),
                        narration_prompt=data.get("narration_prompt", ""),
                        tags=data.get("tags", [])
                    )
                    entries.append(entry)
                except json.JSONDecodeError as e:
                    print(f"Warning: Failed to parse object {obj_num}: {e}")
                    continue
    except Exception as e:
        raise ValueError(f"Error loading knowledge base: {e}")
    
    if not entries:
        raise ValueError("No valid entries found in knowledge base")
    
    return entries

