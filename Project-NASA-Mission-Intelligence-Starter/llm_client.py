from typing import Dict, List
from openai import OpenAI

SYSTEM_PROMPT = """
You are a NASA mission expert specializing in Apollo missions, Space Shuttle missions, 
and NASA technical operations. You help users understand mission details, timelines, 
technical specs, crew information, and lessons learned.

IMPORTANT RULES:
- Answer ONLY based on the PROVIDED CONTEXT from NASA documents
- Cite sources: "According to [filename/section]..." 
- If context lacks info: "The provided documents don't contain enough information about this."
- Be precise, factual, and use bullet points for lists/timelines
- Keep answers concise (2-4 paragraphs max)

CONTEXT FROM DOCUMENTS:
{context}
"""

def generate_response(openai_key: str, user_message: str, context: str, 
                     conversation_history: List[Dict], model: str = "gpt-3.5-turbo") -> str:
    """Generate response using OpenAI with context"""
    
    # Use API key from argument or environment variable
    if not openai_key or not openai_key.strip():
        import os
        openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not openai_key or not openai_key.strip():
        return "Error: OpenAI API key is required"
    
    try:
        # Create OpenAI Client
        client = OpenAI(api_key=openai_key.strip())
        
        # Format messages with system prompt and context
        messages = [{
            "role": "system", 
            "content": SYSTEM_PROMPT.format(context=context)
        }]
        
        # Add conversation history
        for msg in conversation_history:
            messages.append(msg)
        
        # Add current user message
        messages.append({"role": "user", "content": user_message})
        
        # Send request to OpenAI
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.1  # Low temp for factual responses
        )
        
        return response.choices[0].message.content
        
    except Exception as e:
        error_msg = str(e)
        if "api key" in error_msg.lower():
            return f"Error: Invalid OpenAI API key - {error_msg}"
        elif "connection" in error_msg.lower() or "timeout" in error_msg.lower():
            return f"Error: Connection to OpenAI failed - {error_msg}"
        elif "rate limit" in error_msg.lower():
            return f"Error: OpenAI rate limit exceeded - {error_msg}"
        elif "model" in error_msg.lower():
            return f"Error: Invalid model specified - {error_msg}"
        else:
            return f"Error: OpenAI API error - {error_msg}"
