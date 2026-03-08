import os
import gradio as gr
from openai import OpenAI

def chat_fn(message, history):
    api_key = os.getenv("OPENAI_API_KEY")
    
    if not api_key:
        return "Error: OPENAI_API_KEY is not set. Please configure it in Hugging Face Spaces Settings → Secrets, or set it in your local environment."
    
    if not message or not message.strip():
        return ""
    
    try:
        client = OpenAI(api_key=api_key)
        
        messages = [{"role": "system", "content": "You are a concise, helpful assistant focused on data science and machine learning."}]
        
        if history:
            for item in history:
                if isinstance(item, dict):
                    role = item.get("role")
                    content = item.get("content")
                    if role and content:
                        messages.append({"role": role, "content": str(content).strip()})
                elif isinstance(item, (list, tuple)) and len(item) == 2:
                    user_msg, assistant_msg = item
                    if user_msg and str(user_msg).strip():
                        messages.append({"role": "user", "content": str(user_msg).strip()})
                    if assistant_msg and str(assistant_msg).strip():
                        messages.append({"role": "assistant", "content": str(assistant_msg).strip()})
        
        messages.append({"role": "user", "content": str(message).strip()})
        
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=0.7
        )
        
        return response.choices[0].message.content
    
    except Exception as e:
        error_msg = str(e)
        if "401" in error_msg or "Unauthorized" in error_msg:
            return "Error: Invalid API key. Please check your OPENAI_API_KEY in Hugging Face Spaces Settings → Secrets."
        elif "rate limit" in error_msg.lower():
            return "Error: Rate limit exceeded. Please try again in a moment."
        else:
            return f"Error: {error_msg}"

demo = gr.ChatInterface(
    fn=chat_fn,
    title="Data Science AI Assistant",
    description="Ask questions about data science, machine learning, and related topics."
)

host = os.getenv("HOST")
port = int(os.getenv("PORT", 7860))

if __name__ == "__main__":
    if host:
        demo.launch(server_name=host, server_port=port)
    else:
        demo.launch(server_port=port)