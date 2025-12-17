"""Generate answers and stories using Google Gemini."""
import os
import google.generativeai as genai
from typing import List

from rag.loader import KBEntry


def ask_gemini(prompt: str, api_key: str = None, model_name: str = None) -> str:
    """
    Ask Gemini a question with the given prompt.
    
    Args:
        prompt: The prompt to send to Gemini
        api_key: Gemini API key (if None, reads from GEMINI_API_KEY env var)
        model_name: Model name to use (defaults to gemini-1.5-flash)
        
    Returns:
        Response text from Gemini
        
    Raises:
        ValueError: If API key is not found
        Exception: If API call fails
    """
    if api_key is None:
        api_key = os.getenv("GEMINI_API_KEY")
    
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY environment variable not set. "
            "Please set it or pass api_key parameter."
        )
    
    genai.configure(api_key=api_key)
    
    # Try different model names in order of preference
    # Updated with actual available models (tested with user's API key)
    if model_name is None:
        model_names = [
            'gemini-2.5-flash',        # Fastest, recommended
            'gemini-2.5-pro',          # More capable
            'gemini-2.0-flash',        # Alternative
            'gemini-flash-latest',     # Latest flash
            'gemini-pro-latest',       # Latest pro
            'gemini-2.5-flash-lite',   # Lightweight option
        ]
    else:
        model_names = [model_name]
    
    last_error = None
    available_models = []
    
    # First, try to list available models (for debugging)
    try:
        for model in genai.list_models():
            if 'generateContent' in model.supported_generation_methods:
                # Store both full name and short name
                model_short = model.name.replace('models/', '')
                available_models.append(model_short)
    except Exception as list_error:
        # If listing fails, continue with our model list
        pass
    
    # Try each model
    for model_name_to_try in model_names:
        try:
            model = genai.GenerativeModel(model_name_to_try)
            response = model.generate_content(prompt)
            return response.text
        except Exception as e:
            last_error = e
            error_str = str(e).lower()
            # If it's a 404 or not found, try the next model
            if '404' in str(e) or 'not found' in error_str or 'not supported' in error_str:
                continue
            # For other errors, raise immediately
            raise Exception(f"Error calling Gemini API with model {model_name_to_try}: {e}")
    
    # If all models failed, provide helpful error message
    error_msg = f"Error calling Gemini API: All models failed. Last error: {last_error}"
    if available_models:
        error_msg += f"\n\nAvailable models with generateContent: {', '.join(available_models[:5])}"
        error_msg += f"\n\nTry using one of these model names directly."
    else:
        error_msg += "\n\nPossible issues:"
        error_msg += "\n1. Check your API key permissions at https://makersuite.google.com/app/apikey"
        error_msg += "\n2. Ensure billing is enabled for your Google Cloud project"
        error_msg += "\n3. Verify your API key has access to Gemini models"
        error_msg += "\n4. Check the Google AI Service Status: https://status.ai.google.dev/"
    
    raise Exception(error_msg)


def build_qa_prompt(query: str, retrieved_verses: List[tuple]) -> str:
    """
    Build a prompt for question-answering with retrieved context.
    
    Args:
        query: User's question
        retrieved_verses: List of (KBEntry, similarity_score) tuples
        
    Returns:
        Formatted prompt string
    """
    system_prompt = (
        "You are an assistant that explains Hanuman Chalisa using the provided "
        "knowledge base. Do NOT hallucinate outside the KB. Only use information "
        "from the verses provided below. If the question cannot be answered from "
        "the provided verses, politely say so.\n\n"
    )
    
    context_parts = []
    for entry, score in retrieved_verses:
        context_parts.append(
            f"Verse {entry.verse_number} (ID: {entry.id}):\n"
            f"Sanskrit: {entry.text_sanskrit}\n"
            f"Transliteration: {entry.text_transliteration}\n"
            f"Simple Meaning: {entry.meaning_simple_en}\n"
            f"Detailed Meaning: {entry.meaning_detailed_en}\n"
            f"Tags: {', '.join(entry.tags)}\n"
        )
    
    context = "\n".join(context_parts)
    
    full_prompt = (
        f"{system_prompt}"
        f"Context from Knowledge Base:\n{context}\n\n"
        f"Question: {query}\n\n"
        f"Answer (based only on the provided verses):"
    )
    
    return full_prompt


def build_story_prompt(retrieved_verses: List[tuple]) -> str:
    """
    Build a prompt for creative, interesting story generation grounded in knowledge base.
    
    Args:
        retrieved_verses: List of (KBEntry, similarity_score) tuples
        
    Returns:
        Formatted prompt string
    """
    system_prompt = (
        "You are a master storyteller specializing in Indian epics and mythology. "
        "Your task is to create a captivating, meaningful story that is COMPLETELY "
        "grounded in the knowledge base provided below. The story must be:\n"
        "- Very interesting and engaging\n"
        "- Creative in presentation while staying true to the source material\n"
        "- Meaningful and educational\n"
        "- Completely based on the verses and story seeds provided (NO HALLUCINATION)\n"
        "- Rich in detail, character development, and narrative flow\n"
        "- Suitable for children and adults alike\n\n"
        "CRITICAL: Only use information from the provided verses. Do not add details "
        "that are not in the knowledge base. Be creative in HOW you tell the story, "
        "not in WHAT the story contains.\n\n"
    )
    
    story_seeds = []
    verse_info = []
    context_stories = []
    
    for entry, score in retrieved_verses:
        story_seeds.append(entry.story_seed_en)
        verse_info.append(
            f"Verse {entry.verse_number}: {entry.meaning_simple_en}"
        )
        if entry.context_story_en:
            context_stories.append(
                f"Verse {entry.verse_number} Context: {entry.context_story_en}"
            )
    
    seeds_text = "\n\n".join([f"Story Seed {i+1}: {seed}" for i, seed in enumerate(story_seeds)])
    verses_text = "\n".join([f"- {info}" for info in verse_info])
    context_text = "\n".join([f"- {ctx}" for ctx in context_stories]) if context_stories else "None provided"
    
    full_prompt = (
        f"{system_prompt}"
        f"KNOWLEDGE BASE CONTENT (USE ONLY THIS INFORMATION):\n\n"
        f"Verses and Meanings:\n{verses_text}\n\n"
        f"Story Contexts:\n{context_text}\n\n"
        f"Story Seeds:\n{seeds_text}\n\n"
        f"TASK: Write a captivating, creative story (3-4 paragraphs) that:\n"
        f"1. Weaves together ALL the story seeds and contexts above\n"
        f"2. Is completely faithful to the knowledge base (no made-up details)\n"
        f"3. Is engaging, interesting, and meaningful\n"
        f"4. Uses creative storytelling techniques (dialogue, vivid descriptions, emotional depth)\n"
        f"5. Maintains cultural authenticity and educational value\n"
        f"6. Flows naturally from beginning to end\n\n"
        f"Write the story now:"
    )
    
    return full_prompt


def build_image_prompt_text(retrieved_verses: List[tuple]) -> str:
    """
    Combine image prompts from retrieved verses.
    
    Args:
        retrieved_verses: List of (KBEntry, similarity_score) tuples
        
    Returns:
        Combined image prompt text
    """
    prompts = []
    for entry, score in retrieved_verses:
        prompts.append(
            f"Verse {entry.verse_number}: {entry.image_prompt_en}"
        )
    
    return "\n\n".join(prompts)


def build_enhanced_image_prompt(query: str, retrieved_verses: List[tuple]) -> str:
    """
    Build an enhanced image generation prompt from query and retrieved verses.
    
    Args:
        query: User's text query
        retrieved_verses: List of (KBEntry, similarity_score) tuples
        
    Returns:
        Enhanced prompt for image generation
    """
    # Get image prompts from retrieved verses
    verse_prompts = [entry.image_prompt_en for entry, _ in retrieved_verses]
    
    # Build comprehensive prompt
    context = "\n".join([
        f"Scene element {i+1}: {prompt}"
        for i, prompt in enumerate(verse_prompts[:3])  # Top 3
    ])
    
    enhanced_prompt = (
        f"Create a detailed visual scene description for: {query}\n\n"
        f"Based on these epic/mythological scene elements:\n{context}\n\n"
        f"Generate a comprehensive, detailed image prompt that combines these elements "
        f"into a cohesive visual representation suitable for image generation. "
        f"Style: traditional Indian devotional art, cinematic lighting, detailed, vibrant colors."
    )
    
    return enhanced_prompt


def build_sequential_story_images_prompt(query: str, retrieved_verses: List[tuple]) -> str:
    """
    Build a prompt for generating 3 sequential comic-style storytelling images with subtitles.
    Designed for children's education and cultural preservation.
    
    Args:
        query: User's text query
        retrieved_verses: List of (KBEntry, similarity_score) tuples
        
    Returns:
        Formatted prompt string for generating 3 sequential image descriptions
    """
    system_prompt = (
        "You are an expert in Indian epic storytelling and cultural preservation for children. "
        "Create a visual storytelling sequence of 3 comic-style images that narrate a VERY "
        "INTERESTING, MEANINGFUL, and CREATIVE story COMPLETELY based on the knowledge base provided.\n\n"
        "CRITICAL REQUIREMENTS:\n"
        "- Story must be COMPLETELY grounded in the provided verses and contexts (NO HALLUCINATION)\n"
        "- Be creative in HOW you present the story, but stay true to the source material\n"
        "- Comic book style: vibrant colors, clear characters, expressive faces\n"
        "- Each image MUST include a simple subtitle (1-2 sentences) that children can understand\n"
        "- Visual storytelling: images should tell the story even without text\n"
        "- Cultural authenticity: maintain traditional Indian mythological elements\n"
        "- Educational value: teach values, devotion, and cultural heritage\n"
        "- Visual continuity: same characters, consistent art style across all 3 images\n"
        "- Narrative flow: beginning → middle → end, each image advances the story\n"
        "- Make it INTERESTING: use vivid details, emotional moments, dramatic scenes from the KB\n\n"
    )
    
    # Build context from retrieved verses
    verse_context = []
    for entry, score in retrieved_verses:
        verse_context.append(
            f"Verse {entry.verse_number}:\n"
            f"Meaning: {entry.meaning_simple_en}\n"
            f"Story: {entry.context_story_en}\n"
            f"Story Seed: {entry.story_seed_en}\n"
        )
    
    context_text = "\n".join(verse_context)
    
    full_prompt = (
        f"{system_prompt}"
        f"Topic: {query}\n\n"
        f"Story Context:\n{context_text}\n\n"
        f"TASK: Create 3 comic-style image descriptions with child-friendly subtitles.\n\n"
        f"OUTPUT FORMAT (exactly as shown):\n"
        f"IMAGE 1:\n"
        f"VISUAL: [Comic-style description: characters, action, setting, colors, style]\n"
        f"SUBTITLE: [Simple 1-2 sentence subtitle for children, explaining what's happening]\n\n"
        f"IMAGE 2:\n"
        f"VISUAL: [Comic-style description: continuation of story, same characters, progression]\n"
        f"SUBTITLE: [Simple 1-2 sentence subtitle for children, explaining what's happening]\n\n"
        f"IMAGE 3:\n"
        f"VISUAL: [Comic-style description: conclusion, resolution, same characters]\n"
        f"SUBTITLE: [Simple 1-2 sentence subtitle for children, explaining the conclusion]\n\n"
        f"IMAGE GENERATION PROMPT GUIDELINES:\n"
        f"- Style: Indian comic book art, vibrant colors, clear expressions, child-friendly\n"
        f"- Format: Each VISUAL description should be a complete image generation prompt\n"
        f"- Include: Character descriptions, actions, emotions, setting, colors, art style\n"
        f"- Subtitles: Simple English, 1-2 sentences, educational, culturally respectful\n"
        f"- Story flow: Each image must logically follow the previous one\n"
        f"- Cultural preservation: Authentic representation of Indian mythology\n\n"
        f"Now generate the 3 sequential comic-style image descriptions with subtitles:"
    )
    
    return full_prompt


def parse_sequential_image_descriptions(response_text: str) -> List[tuple]:
    """
    Parse the LLM response to extract 3 image descriptions with subtitles.
    
    Args:
        response_text: LLM response containing image descriptions
        
    Returns:
        List of tuples: [(visual_description, subtitle), ...] for 3 images
    """
    import re
    
    results = []
    
    # Try to parse structured format: IMAGE 1: VISUAL: ... SUBTITLE: ...
    pattern = r"IMAGE\s+(\d+)[:\s]+VISUAL:\s*(.*?)(?=SUBTITLE:|IMAGE\s+\d+|$)"
    subtitle_pattern = r"SUBTITLE:\s*(.*?)(?=IMAGE\s+\d+|VISUAL:|$)"
    
    # Find all image sections
    image_sections = re.split(r"IMAGE\s+\d+", response_text, flags=re.IGNORECASE)
    
    for i in range(1, 4):  # For images 1, 2, 3
        visual_desc = ""
        subtitle = ""
        
        # Try to find VISUAL and SUBTITLE for this image
        section_pattern = rf"IMAGE\s+{i}[:\s]+VISUAL:\s*(.*?)(?=SUBTITLE:|IMAGE\s+{i+1}|$)"
        visual_match = re.search(section_pattern, response_text, re.IGNORECASE | re.DOTALL)
        if visual_match:
            visual_desc = visual_match.group(1).strip()
        
        subtitle_section_pattern = rf"IMAGE\s+{i}.*?SUBTITLE:\s*(.*?)(?=IMAGE\s+{i+1}|VISUAL:|$)"
        subtitle_match = re.search(subtitle_section_pattern, response_text, re.IGNORECASE | re.DOTALL)
        if subtitle_match:
            subtitle = subtitle_match.group(1).strip()
        
        # If we found both, add them
        if visual_desc or subtitle:
            if not visual_desc:
                # Try to extract from general section
                general_pattern = rf"IMAGE\s+{i}[:\s]+(.*?)(?=IMAGE\s+{i+1}|$)"
                general_match = re.search(general_pattern, response_text, re.IGNORECASE | re.DOTALL)
                if general_match:
                    content = general_match.group(1).strip()
                    # Split by SUBTITLE if present
                    if "SUBTITLE:" in content or "Subtitle:" in content:
                        parts = re.split(r"SUBTITLE:|Subtitle:", content, flags=re.IGNORECASE)
                        visual_desc = parts[0].replace("VISUAL:", "").strip() if len(parts) > 0 else ""
                        subtitle = parts[1].strip() if len(parts) > 1 else ""
                    else:
                        visual_desc = content
            results.append((visual_desc, subtitle))
    
    # If we don't have 3 results, try alternative parsing
    if len(results) < 3:
        # Try paragraph-based parsing
        paragraphs = [p.strip() for p in response_text.split('\n\n') if p.strip() and len(p.strip()) > 30]
        if len(paragraphs) >= 3:
            for para in paragraphs[:3]:
                # Try to split visual and subtitle
                if "SUBTITLE:" in para or "Subtitle:" in para:
                    parts = re.split(r"SUBTITLE:|Subtitle:", para, flags=re.IGNORECASE)
                    visual = parts[0].replace("VISUAL:", "").strip() if len(parts) > 0 else para
                    sub = parts[1].strip() if len(parts) > 1 else ""
                    results.append((visual, sub))
                else:
                    results.append((para, ""))
    
    # Ensure we have exactly 3
    while len(results) < 3:
        results.append(("", ""))
    
    return results[:3]


def build_image_to_text_prompt(image_caption: str, retrieved_verses: List[tuple]) -> str:
    """
    Build a prompt for identifying and explaining an image using RAG context.
    
    Args:
        image_caption: Caption/description of the uploaded image
        retrieved_verses: List of (KBEntry, similarity_score) tuples
        
    Returns:
        Formatted prompt string
    """
    system_prompt = (
        "You are an expert in Indian epics and mythology. Based on the image description "
        "and the provided knowledge base, identify the scene, characters, and story. "
        "Provide a detailed explanation grounded in the authentic sources provided.\n\n"
    )
    
    context_parts = []
    for entry, score in retrieved_verses:
        context_parts.append(
            f"Verse {entry.verse_number} (ID: {entry.id}):\n"
            f"Sanskrit: {entry.text_sanskrit}\n"
            f"Transliteration: {entry.text_transliteration}\n"
            f"Meaning: {entry.meaning_simple_en}\n"
            f"Detailed Meaning: {entry.meaning_detailed_en}\n"
            f"Story Context: {entry.context_story_en}\n"
            f"Tags: {', '.join(entry.tags)}\n"
        )
    
    context = "\n".join(context_parts)
    
    full_prompt = (
        f"{system_prompt}"
        f"Image Description:\n{image_caption}\n\n"
        f"Relevant Knowledge Base Context:\n{context}\n\n"
        f"Please provide:\n"
        f"1. Identification of the scene and characters (if recognizable)\n"
        f"2. Which verse(s) or story this image relates to\n"
        f"3. A detailed explanation of the scene based on the knowledge base\n"
        f"4. Any additional context or story elements that connect to this image"
    )
    
    return full_prompt


def translate_text(text: str, target_language: str, api_key: str = None) -> str:
    """
    Translate text to the target language using Gemini.
    
    Args:
        text: Text to translate
        target_language: Target language name (e.g., "Hindi", "Marathi")
        api_key: Gemini API key
        
    Returns:
        Translated text
    """
    if not text or not target_language or target_language.lower() == "english":
        return text
        
    prompt = (
        f"Translate the following text into {target_language}. "
        f"Maintain the original tone, meaning, and cultural nuance. "
        f"Provide ONLY the translated text without any introduction or quotes.\n\n"
        f"Text to translate:\n{text}"
    )
    
    try:
        return ask_gemini(prompt, api_key)
    except Exception as e:
        print(f"Translation failed: {e}")
        return text
