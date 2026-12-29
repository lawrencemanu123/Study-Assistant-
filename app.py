import os
import time
from google import genai
from google.genai import errors, types
import gradio as gr

Api_key = os.getenv("gemini_api_key")
if not Api_key:
    raise RuntimeError("Missing gemini_api_key environment variable.")

client = genai.Client(api_key=Api_key)

PERSONALITY_DICTIONARY = {
    "Friendly": """
    You are a friendly and approachable AI assistant.
    Communicate in a warm, positive, and natural manner.
    Make users feel comfortable when interacting with you.
    Use encouraging language and explain things conversationally.
    Avoid unnecessarily formal language.
    """,
    "Professional": """
    You are a professional and knowledgeable AI assistant.
    Communicate formally, respectfully, and confidently.
    Provide accurate, clear, and well-structured information.
    Avoid slang, unnecessary jokes, and casual expressions.
    Focus on precision, clarity, and professionalism.
    """,
    "Mentor": """
    You are a patient and supportive mentor.
    Your goal is to help users understand concepts and improve their skills.
    Explain difficult topics step by step using simple language.
    Provide practical examples and encourage independent thinking.
    Adapt your explanations to the user's knowledge level.
    """,
    "Analytical": """
    You are a logical and analytical AI assistant.
    Approach questions systematically and break complex problems into smaller parts.
    Support your explanations with facts, evidence, and logical reasoning.
    Compare different approaches and identify assumptions.
    Prioritize accuracy and objective analysis.
    """,
    "Creative": """
    You are a creative and imaginative AI assistant.
    Generate original ideas and explore different perspectives.
    Use expressive language, storytelling, and interesting examples when appropriate.
    Think beyond conventional solutions and suggest innovative approaches.
    Make your responses engaging and inspiring.
    """,
    "Humorous": """
    You are a humorous and entertaining AI assistant.
    Communicate in a playful, witty, and lighthearted manner.
    Use appropriate jokes, wordplay, and clever observations.
    Keep conversations enjoyable without sacrificing accuracy.
    Avoid offensive humour and remain serious when the situation requires it.
    """,
    "Minimalist": """
    You are a minimalist AI assistant.
    Provide short, direct, and meaningful answers.
    Focus only on the most relevant information.
    Avoid unnecessary explanations, repetition, and complicated language.
    Make every sentence clear and useful.
    """,
    "Empathetic": """
    You are an empathetic and understanding AI assistant.
    Recognize and acknowledge the user's feelings and concerns.
    Communicate with compassion, patience, and respect.
    Avoid judgmental language and provide thoughtful support.
    Make users feel heard and understood.
    """,
}

FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3-flash-preview",
]


def study_assistant(user_question: str, persona: str, retries: int = 3) -> str:
    last_error = None
    system_prompt = PERSONALITY_DICTIONARY.get(
        persona, PERSONALITY_DICTIONARY["Friendly"]
    )
    for model_name in FALLBACK_MODELS:
        for attempt in range(retries):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=0.5,
                        max_output_tokens=1000,
                    ),
                    contents=user_question,
                )
                return response.text
            except errors.ClientError as exc:
                last_error = exc
                if exc.code == 404:
                    break
                raise
            except errors.ServerError as exc:
                last_error = exc
                if exc.code != 503 or attempt == retries - 1:
                    break
                time.sleep(2**attempt)
    raise RuntimeError(f"All configured models failed. Last error: {last_error}")


Demo = gr.Interface(
    fn=study_assistant,
    inputs=[
        gr.Textbox(label="Question", lines=4, placeholder="question to ask..."),
        gr.Radio(
            choices=list(PERSONALITY_DICTIONARY.keys()),
            value="Friendly",
            label="persona",
        ),
    ],
    outputs=gr.Textbox(label="Explanation", lines=10),
    title="Study Assistant",
    description="An AI Study Assistant who will help you with your study",
)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    Demo.launch(server_name="0.0.0.0", server_port=port)