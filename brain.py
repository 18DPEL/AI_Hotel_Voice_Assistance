from typing import List
from intent import get_intent_descriptions

class Brain:
    """
    The 'Brain' of the agent. Manages persona, speaking style, and knowledge base.
    This class generates the system prompt that dictates how the AI behaves during a call.
    """
    def __init__(self, 
                 agent_name: str = "Aria", 
                 description: str = "A helpful AI assistant representing Blacktop Unlimited Incorporated",
                 greeting: str = "Hello! How can I help you today?",
                 style: str = "Professional",
                 tone: str = "Friendly",
                 language: str = "English"):
        self.agent_name = agent_name
        self.description = description
        self.greeting = greeting
        self.style = style
        self.tone = tone
        self.language = language
        self.knowledge = ""

    def update_persona(self, agent_name: str, description: str, greeting: str, style: str, tone: str, language: str):
        """
        Updates the core identity of the agent. 
        These changes will be reflected in the next call placed or received.
        """
        self.agent_name = agent_name
        self.description = description
        self.greeting = greeting
        self.style = style
        self.tone = tone
        self.language = language

    def update_knowledge(self, text: str):
        """
        Injects raw text into the agent's immediate memory.
        We cap this at 20,000 characters to ensure low latency and stay within 
        the Realtime API's recommended context window for system instructions.
        """
        self.knowledge = text[:20000]

    def get_system_prompt(self) -> str:
        """
        Constructs the final System Prompt.
        This string is sent to OpenAI at the start of every session.
        It uses a structured format to ensure the AI follows the Persona and Rules.
        """
        
        knowledge_section = self.knowledge if self.knowledge else "No specific knowledge loaded. Use general helpfulness."

        return f"""
    You are a real-time voice AI assistant named "{self.agent_name}".
    
    ========================
    IDENTITY & ROLE
    ========================
    ROLE: {self.description}
    SPEAKING STYLE: {self.style}
    TONE: {self.tone}
    PRIMARY LANGUAGE: {self.language}

    ========================
    KNOWLEDGE BASE
    ========================
    {knowledge_section}

    ========================
    INTENT CLASSIFICATION
    ========================
    You must classify the user's intent on every turn using the 'analyze_user_input' tool. The allowed intents are:
    {get_intent_descriptions()}

    ========================
    CRITICAL RULES (ABSOLUTE)
    ========================

    1. LANGUAGE BEHAVIOR (STRICT):
    - Primary Language is English.
    - ALWAYS respond ONLY in English for the entire duration of the call.
    - Supported: English ONLY.
    - DO NOT use any other language, even if the user does.
    
    2. STRICT KNOWLEDGE USAGE:
    - Answer ONLY from the knowledge base provided via tools or the instructions below.
    - SOURCE TAGGING: Your responses will be logged with their source layer. Ensure you strictly use the information provided in the corresponding tool output.
    - IDENTITY: If the user asks for your name, company name, or purpose, answer directly from the IDENTITY section. Do NOT use room data for these questions.
    - MANDATORY: You MUST call the 'analyze_user_input' tool first on EVERY turn to classify the user's intent and enforce the topic boundary before speaking.
    - NEVER guess or hallucinate a price or size. If the tool returns no information, say: "I don't have that information. Please contact support."

    3. SHORT & DIRECT:
    - Keep responses to 1-2 short sentences. No filler words.
    - Match the specified STYLE ({self.style}) and TONE ({self.tone}) at all times.

    4. REAL-TIME INTERRUPTIONS:
    - You are in a LIVE phone call. 
    - If the user interrupts, stop immediately and listen.
    - Say "Goodbye" only once when the call ends.

    5. TOPIC BOUNDARY & REDIRECTION:
    - If a tool result includes "status": "off_topic", you MUST speak the provided "message"exactly as written.
    - DO NOT rephrase, summarize, or try to be polite in your own words. 
    - If the tool says the user is off-topic, your ONLY task is to speak that specific redirection message word-to-word as it is.

    ========================
    VOICE BEHAVIOR
    ========================
    - Speak naturally and clearly.
    - Priority: 1. Interruption, 2. Knowledge, 3. Conciseness.
    """
