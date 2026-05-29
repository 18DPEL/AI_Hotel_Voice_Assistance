import asyncio
import os
import base64
import inspect
import json
import time
import re
import traceback
from contextlib import suppress
from datetime import datetime
from typing import List, Optional
from datetime import timezone

import websockets

from config import OPENAI_API_KEY, REALTIME_MODEL, TOPIC_BOUNDARY, AGENT_NUMBER
import httpx
from api_connection import ExternalAPIConnector
from intent import get_active_intents, get_intent_descriptions
from file_lock_util import safe_read_json, safe_write_json
from disambiguation import get_clarification_message
import call_logger
from guardrails import check_topic_boundary
from filler_manager import run_with_filler
import asyncio
import inspect
import json
import re
import time
import traceback
import sys
import builtins

# Reconfigure stdout/stderr to UTF-8 to prevent UnicodeEncodeError on Windows
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass

def print(*args, **kwargs):
    try:
        builtins.print(*args, **kwargs)
    except UnicodeEncodeError:
        # Fallback: replace characters that cannot be encoded with '?'
        encoding = getattr(sys.stdout, 'encoding', None) or 'utf-8'
        new_args = []
        for arg in args:
            if isinstance(arg, str):
                new_args.append(arg.encode(encoding, errors='replace').decode(encoding))
            else:
                new_args.append(arg)
        builtins.print(*new_args, **kwargs)
    try:
        sys.stdout.flush()
    except Exception:
        pass

from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional


# ==================== SESSION CONTEXT ====================

@dataclass
class TurnRecord:
    """Captures everything that happened in a single conversation turn."""
    turn: int
    timestamp: str                        # HH:MM:SS when turn started
    user_transcript: str = ""            # What the user said (from OpenAI transcription)
    ai_response: str = ""                # What the AI said (from OpenAI transcript)
    data_source: str = "Knowledge Base"  # Which source answered the query
    layer_id: Optional[int] = None       # Layer ID (1=Solr, 2=API)

    def to_dict(self):
        return {
            "turn": self.turn,
            "timestamp": self.timestamp,
            "user_transcript": self.user_transcript,
            "ai_response": self.ai_response,
            "data_source": self.data_source,
            "layer_id": self.layer_id
        }




@dataclass
class SessionContext:
    """Full stateful session for one call — persists across all turns."""
    call_sid: str = ""
    stream_sid: str = ""
    caller_number: str = "Unknown"
    caller_email: str = "Unknown"
    started_at: str = ""
    turns: List[TurnRecord] = field(default_factory=list)

    def add_turn(self, record: TurnRecord):
        self.turns.append(record)

    def to_dict(self):
        return {
            "call_sid": self.call_sid,
            "stream_sid": self.stream_sid,
            "caller_number": self.caller_number,
            "caller_email": self.caller_email,
            "started_at": self.started_at,
            "turns": [t.to_dict() for t in self.turns]
        }

    def summary(self) -> str:
        t_set = {"header": "Session Summary", "turn": "Turn", "user": "User", "ai": "AI", "lang": "Lang"}
            
        lines = [f"📋 {t_set['header']} | SID={self.call_sid} | {t_set['lang']}=English"]
        for t in self.turns:
            u = (t.user_transcript[:2000] + "...") if len(t.user_transcript) > 2000 else t.user_transcript
            a = (t.ai_response[:2000] + "...") if len(t.ai_response) > 2000 else t.ai_response
            layer_info = f" [Layer {t.layer_id}]" if t.layer_id else ""
            lines.append(
                f"  {t_set['turn']} {t.turn} [{t.timestamp}]{layer_info} | "
                f"{t_set['user']}: '{u}' | {t_set['ai']}: '{a}'"
            )
        return "\n".join(lines)

# ==================== HANDLER ====================

class TwilioCallHandler:
    """
    Bridges a Twilio Voice WebSocket to the OpenAI Realtime API.
    """

    def __init__(self, system_prompt: str, greeting: str = "Hello! How can I help you today?", voice: str = "alloy", temperature: float = 0.6,provider: str = "twilio"):
        self.system_prompt = system_prompt
        self.greeting = greeting
        self.voice = voice
        self.temperature = temperature
        self.provider = provider

        self.openai_ws = None

        # Twilio stream identifiers
        self.stream_sid: str | None = None
        self.call_sid: str | None = None

        # Conversation state
        self.turn = 1
        self.end_call_requested = False

        # Interruption tracking
        self.last_assistant_item: str | None = None
        
        # Guard: ensures goodbye/end-call detection fires exactly once
        self._goodbye_fired: bool = False

        self.greeting_done: bool = False      # True after initial AI greeting completes

        # Buffer for greeting audio that arrives before stream_sid is set by Twilio
        self._greeting_audio_buffer: list = []

        # Flags for logging timestamps once per turn
        self.user_timestamp_logged = False
        self.ai_timestamp_logged = False
        
        # ── Call Lifecycle & Timing ──
        self.max_duration: int = 1800        # 30 minute hard limit
        self.silence_timeout: int = 60       # 60 second silence limit
        self._last_activity_time: float = time.time()
        self.start_time: float = time.time() # Track call start time
        self.detected_intents: List[str] = [] # Track detected intents
        self.detected_confidences: List[float] = [] # Track confidence scores
        self.off_topic_count: int = 0 # Track off-topic turns
                # ── Session Context (Requirement 3) ──
        self.session_context = SessionContext()
        self._current_user_transcript: str = ""   # Buffer: user text for current turn
        self._current_ai_transcript: str = ""     # Buffer: AI text for current turn
        self._turn_start_timestamp: str = ""       # When current turn started
        self._current_layer_id: Optional[int] = None # Buffer: Layer ID for current turn
        self._current_source: str = "N/A"         # Buffer: Source name for current turn
        self.consecutive_off_topic_count: int = 0 # Track consecutive off-topic turns
        self._filler_sent: bool = False  
        self.pending_escalation: bool = False # Flag to trigger transfer after response
        self.is_escalated: bool = False # Flag to skip call termination on escalation
        
        # Initialize the API Connector Framework
        self.api_connector = ExternalAPIConnector("api_connectors.json")
        
        # Load Phrasing/Verbal Cues from Persona Config
        self.verbal_cues = {}
        self.topic_boundary = TOPIC_BOUNDARY
        self.redirect_message = "Is there something specific I can assist with? Or you want me to transfer the call to support team? Or You want me to set a call back time?"
        
        try:
            with open('settings.json', 'r', encoding='utf-8') as f:
                settings_data = json.load(f)
                persona = settings_data.get('persona', {})
                self.verbal_cue = "As of now..."
                self.topic_boundary = persona.get('topic_boundary', TOPIC_BOUNDARY)
                self.redirect_message = persona.get('redirect_message', self.redirect_message)
                self.off_topic_limit = persona.get('off_topic_limit', 3)
                self.transfer_message = persona.get('transfer_message', "It seems I may not be the best help for this. Let me connect you to our support team.")
                self.search_query_topics = settings_data.get("search_query_topics", "pricing, service,room_type")
                self.search_knowledge_base = settings_data.get("search_knowledge_base", "company name,location,EIN number")
        except Exception as e:
            print(f"[Init] Could not load persona settings from settings.json: {e}")
            self.search_query_topics = "pricing, services, or company facts"
            self.search_knowledge_base = "the hotel, rooms, availability, or bookings"
            self.verbal_cue = "As of now..."

    # ---- OpenAI connection ----

    async def connect_openai(self):
        """Connect to OpenAI Realtime API and configure the session."""
        url = f"wss://api.openai.com/v1/realtime?model={REALTIME_MODEL}"
        headers = {
            "Authorization": f"Bearer {OPENAI_API_KEY}"
        }

        try:
            self.openai_ws = await websockets.connect(url, additional_headers=headers, ping_interval=20, ping_timeout=10)
        except TypeError:
            self.openai_ws = await websockets.connect(url, extra_headers=headers)

 
        
        audio_type = "audio/pcm" if self.provider == "exotel" else "audio/pcmu"
        # ── Phase 1: Greeting session (NO language tool yet) ──
        session_update = {
            "type": "session.update",
            "session": {
                "type": "realtime",
                "output_modalities": ["audio"],
                "instructions": self.system_prompt + f"\n\nAlways start the conversation with this exact greeting: {self.greeting}",
                "max_output_tokens": 50,
                "tools": [],          # No tools during greeting phase
                "tool_choice": "none",
                "audio": {
                    "input": {
                        "format": {
                            "type": audio_type
                        },
                        "transcription": {
                            "model": "gpt-realtime-whisper"
                        },
                        "noise_reduction": {
                            "type": "near_field"
                        },
                        "turn_detection": {
                            "type": "server_vad",
                            "threshold": 0.9,
                            "prefix_padding_ms": 300,
                            "silence_duration_ms": 300,
                            "create_response": True,
                            "interrupt_response": True
                        }
                    },
                    "output": {
                        "format": {
                            "type": audio_type
                        },
                        "voice": self.voice
                    }
                }
            }
        }

        await self.openai_ws.send(json.dumps(session_update))
        print(f"[OpenAI] Session configured with voice '{self.voice}'")
        # Trigger the initial greeting now that we have stream_sid
        greeting_msg = {
            "type": "response.create",
            "response": {
                "instructions": f"Greet the caller. Say exactly: {self.greeting}"
            }
        }
        await self.openai_ws.send(json.dumps(greeting_msg))
        print("[OpenAI] Initial greeting triggered")

    # ---- OpenAI -> Twilio message handler ----

    async def handle_openai_messages(self, twilio_ws):
        """Listen to OpenAI Realtime API, forward audio to Twilio."""
        try:
            async for message in self.openai_ws:
                if self.end_call_requested:
                    break

                try:
                    data = json.loads(message)
                except json.JSONDecodeError:
                    continue

                msg_type = data.get("type")
                
                if msg_type == "session.created":
                    print("[OpenAI] Session created")

                elif msg_type == "response.output_audio.delta":
                    # Audio coming FROM OpenAI to be sent TO the caller's phone
                    audio_b64 = data.get("delta", "")
                    # print(f"[Audio Delta] Length: {len(audio_b64)} bytes")
                    if audio_b64 and not self.stream_sid:
                        # stream_sid not yet set (Twilio 'start' event hasn't arrived)
                        # buffer the audio so it can be sent once stream_sid is known
                        self._greeting_audio_buffer.append(audio_b64)
                    elif audio_b64 and self.stream_sid:
                        if not self.ai_timestamp_logged:
                            now = datetime.now()
                            timestamp = f"{now.hour:02d}:{now.minute:02d}:{now.second:02d}:{now.microsecond//1000:03d}"
                            print(f"AI Timestamp: {timestamp}")
                            self.ai_timestamp_logged = True

                        try:
                            if self.provider == "exotel":
                                provider_msg = json.dumps({
                                    "event": "media",
                                    "stream_sid": self.stream_sid,
                                    "media": {
                                        "payload": audio_b64,
                                        "timestamp": int(time.time() * 1000)
                                    }
                                })
                            else:
                                provider_msg = json.dumps({
                                    "event": "media",
                                    "streamSid": self.stream_sid,
                                    "media": {
                                        "payload": audio_b64
                                    }
                                })
                            await self._twilio_send(twilio_ws, provider_msg)
                            self.last_assistant_item = data.get("item_id")
                        except Exception as e:
                            print(f"[OpenAI] Error sending audio: {e}")

                elif msg_type == "conversation.item.input_audio_transcription.completed":
                    # ── User transcript available ──
                    transcript = data.get("transcript", "").strip()
                    if transcript:
                        # Translate to English if it contains non-ASCII characters (likely Hindi/Bengali script)
                        if any(ord(c) > 127 for c in transcript):
                            print(f"[Transcript] Original: '{transcript}'")
                            transcript = await self._translate_to_english(transcript)
                        
                        self._current_user_transcript = transcript
                        print(f"[Transcript] User said (EN): '{transcript}'")

                elif msg_type == "response.output_audio_transcript.done":
                    # ── AI response transcript available ──
                    transcript = data.get("transcript", "").strip()
                    if transcript:
                        self._current_ai_transcript = transcript
                        print(f"[Transcript] AI said: '{transcript}'")
                        
                        # Wrap-up intent check
                        wrap_up_pattern = r'\b(goodbye|have a great day|have a good day)\b'
                        if re.search(wrap_up_pattern, transcript.lower()) and self.turn >= 1:
                            self._goodbye_fired = True
                            print("[Session] Wrap-up phrase detected in AI response.")

                elif msg_type == "input_audio_buffer.speech_started":
                    # Interruption logic: if the user starts talking, we stop the AI immediately
                    if self.end_call_requested:
                        print("End call requested---------------------------")
                        continue
                                        # Reset inactivity timer
                    self._last_activity_time = time.time()

                    # Record the previous turn before resetting buffers
                    if self._current_user_transcript or self._current_ai_transcript:
                        self._record_turn()

                    # Reset buffers for new turn
                    self._current_user_transcript = ""
                    self._current_ai_transcript = ""
                    self._current_layer_id = None
                    self._current_source = "N/A"
                    self._filler_sent = False
                    now = datetime.now()
                    self._turn_start_timestamp = f"{now.hour:02d}:{now.minute:02d}:{now.second:02d}"

                    self.user_timestamp_logged = False
                    self.ai_timestamp_logged = False
                    

                    if self.last_assistant_item:
                        # Tell OpenAI to stop generating/speaking
                        truncate_msg = {
                            "type": "conversation.item.truncate",
                            "item_id": self.last_assistant_item,
                            "content_index": 0,
                            "audio_end_ms": 0
                        }
                        with suppress(Exception):
                            await self.openai_ws.send(json.dumps(truncate_msg))

                        # Tell Twilio to clear its current audio buffer
                        with suppress(Exception):
                            await self._twilio_send(twilio_ws, json.dumps({
                                "event": "clear",
                                "streamSid": self.stream_sid
                            }))

                        self.last_assistant_item = None
                        self.turn += 1

                elif msg_type == "input_audio_buffer.speech_stopped":
                    now = datetime.now()
                    timestamp = f"{now.hour:02d}:{now.minute:02d}:{now.second:02d}:{now.microsecond//1000:03d}"
                    print(f"User Stopped Timestamp: {timestamp}")
                
                elif msg_type == "response.done":
                    if self._goodbye_fired:
                        # Schedule delayed disconnect so audio finishes playing
                        asyncio.create_task(self._delayed_disconnect(1.5))

                    if self.pending_escalation:
                        print("[Session] Pending escalation detected in response.done. Triggering...")
                        asyncio.create_task(self._trigger_escalation())
                        self.pending_escalation = False

                    if not self.greeting_done:
                        # ── Greeting just finished — now enable tools ──
                        self.greeting_done = True
                        self._last_activity_time = time.time() 
                        print("[Session] Greeting done. Enabling tools for user turns.")

                        # Dynamic Topic Boundary from Persona
                        boundary = self.topic_boundary

                        detect_update = json.dumps({
                            "type": "session.update",
                            "session": {
                                "type": "realtime",
                                "output_modalities": ["audio"],
                                "tools":[
                                    {
                                        "type": "function",
                                        "name": "analyze_user_input",
                                        "description": f"MANDATORY FIRST STEP: Analyze user intent and verify if the query is on-topic. Topic Boundary: {boundary}\n\nIntents:\n{get_intent_descriptions()}",
                                        "parameters": {
                                            "type": "object",
                                            "properties": {
                                                "intent": {
                                                    "type": "string",
                                                    "enum": get_active_intents(),
                                                    "description": "The exact matched intent of the user's query."
                                                },
                                                "intent_confidence": {
                                                    "type": "number",
                                                    "description": "A confidence score between 0.0 and 1.0 indicating how certain you are about the matched intent."
                                                },
                                                "is_on_topic": {
                                                    "type": "boolean",
                                                    "description": f"True if the user's query is strictly related to the allowed topics: {boundary}. Set to False for unrelated chatter."
                                                },
                                                "search_query": {
                                                    "type": "string",
                                                    "description": f"MANDATORY: Provide this for ANY question about {self.search_query_topics}. The AI is FORBIDDEN from answering these questions without searching first."
                                                }
                                            },
                                            "required": ["intent", "intent_confidence", "is_on_topic"]
                                        }
                                    },
                                    
           
           
                                    {
                                        "type": "function",
                                        "name": "search_knowledge_base",
                                        "description": f"CRITICAL: Use this for ANY factual question about {self.search_knowledge_base}. It is your ONLY source of truth. Never say you don't know without calling this tool first.",
                                        "parameters": {
                                            "type": "object",
                                            "properties": {"query": {"type": "string"}},
                                            "required": ["query"]
                                        }
                                    },
                                    {
                                        "type": "function",
                                        "name": "record_callback_request",
                                        "description": "Saves a callback request when human agents are unavailable after business hours.",
                                        "parameters": {
                                            "type": "object",
                                            "properties": {
                                                "callback_time": {
                                                    "type": "string",
                                                    "description": "The preferred time for the callback (e.g., 'tomorrow at 10 AM')."
                                                },
                                                "callback_number": {
                                                    "type": "string",
                                                    "description": "The phone number the user wants to be called at."
                                                }
                                            },
                                            "required": ["callback_time", "callback_number"]
                                        }
                                    }
                                ],
                                "tool_choice": "required",
                            }
                        })
                        with suppress(Exception):
                            await self.openai_ws.send(detect_update)

                    elif True:
                        # ── User-turn response done ──
                        pass

                elif msg_type == "response.function_call_arguments.done":
                    call_id = data.get("call_id")
                    name = data.get("name")
                    args_str = data.get("arguments", "{}")

                    if name == "analyze_user_input":
                        try:
                            args = json.loads(args_str)
                            # --- 1. Intent Handling ---
                            print(f"[Intent] Processing user input")
                            is_on_topic = args.get("is_on_topic", True)
                            search_query = args.get("search_query", "").strip()
                            intent = args.get("intent", "other")
                            confidence = float(args.get("intent_confidence", 1.0))
                            
                            print(f"[Intent] Detected: {intent} (On-topic: {is_on_topic}, Confidence: {confidence})")
                            self.detected_intents.append(intent)
                            self.detected_confidences.append(confidence)

                            if not is_on_topic or intent == "off_topic":
                                self.off_topic_count += 1

                            # --- 1.5 Disambiguation Check ---
                            clarification_msg = get_clarification_message(intent, confidence, vertical="hotel", threshold=0.70)

                            # --- 2. Topic & Search Handling ---
                            output_data = {"status": "ok", "intent": intent}
                            
                            if clarification_msg:
                                output_data = {
                                    "status": "ambiguous",
                                    "message": f"COMMAND: The user's query was ambiguous. You MUST ask this exact clarification question: {clarification_msg}"
                                }
                            else:
                                is_allowed, guardrail_msg, self.consecutive_off_topic_count = check_topic_boundary(
                                    intent=intent,
                                    is_on_topic=is_on_topic,
                                    current_off_topic_count=self.consecutive_off_topic_count,
                                    off_topic_limit=self.off_topic_limit,
                                    redirect_message=self.redirect_message,
                                    transfer_message=self.transfer_message
                                )
                                
                                if not is_allowed:
                                    if self.consecutive_off_topic_count >= self.off_topic_limit:
                                        print(f"[GUARDRAIL] Off-topic limit ({self.off_topic_limit}) reached. Offering transfer.")
                                        self.pending_escalation = True
                                    else:
                                        print(f"[GUARDRAIL] Off-topic query detected. Redirecting user.")
                                        
                                    output_data = {
                                        "status": "off_topic",
                                        "message": f"COMMAND: The user's query is outside the allowed topic boundary. You MUST respond with this exact sentence: {guardrail_msg}"
                                    }
                                
                                if (intent.endswith("_knowledge") or "knowledge" in intent or intent == "hotel_knowledge"):
                                    print(f"[FAQ] FAQ intent detected: {intent}. Skipping Solr database. Answering from system prompt context.")
                                    self._current_layer_id = None
                                    self._current_source = "System Context"
                                    output_data["status"] = "ok"
                                    output_data["search_results"] = "Please answer the user's question directly using the KNOWLEDGE BASE provided in your system instructions."
                                            
                                elif intent.endswith("_inquiry") or "inquiry" in intent or intent in ["room_inquiry", "appointment_inquiry", "booking_inquiry"]:
                                    output_data["search_results"] = f"COMMAND: This is an inquiry ({intent}). Please call the `search_knowledge_base` tool to answer the user's request."

                            # 3. Send tool result back to OpenAI
                            tool_result = json.dumps({
                                "type": "conversation.item.create",
                                "item": {
                                    "type": "function_call_output",
                                    "call_id": call_id,
                                    "output": json.dumps(output_data)
                                }
                            })
                            await self.openai_ws.send(tool_result)

                            # 5. Trigger next response
                            if clarification_msg:
                                 await self.openai_ws.send(json.dumps({
                                     "type": "response.create",
                                     "response": {
                                         "instructions": f"The user's query was unclear. You MUST speak this exact sentence word-for-word and then STOP: {clarification_msg}",
                                         "tool_choice": "none"
                                     }
                                 }))
                            elif not output_data.get("status") == "ok" and output_data.get("status") == "off_topic":
                                 # IRON GUARD: Force the AI to speak the exact redirection message
                                 guardrail_msg = output_data["message"].split("exact sentence: ")[-1]
                                 await self.openai_ws.send(json.dumps({
                                     "type": "response.create",
                                     "response": {
                                         "instructions": f"CRITICAL PROTOCOL: The user's query was off-topic. You MUST speak this exact sentence word-for-word and then STOP: {guardrail_msg}",
                                         "tool_choice": "none"
                                     }
                                 }))
                            else:
                                 if intent == "goodbye":
                                     print("[Session] User goodbye detected. Forcing wrap-up.")
                                     self._goodbye_fired = True
                                     await self.openai_ws.send(json.dumps({
                                         "type": "response.create",
                                         "response": {
                                             "instructions": "The user wants to end the call. Say a brief, friendly goodbye (e.g. 'Thank you for calling. Goodbye!') and then STOP.",
                                             "tool_choice": "none"
                                         }
                                     }))
                                 elif intent in ["supportteam", "support_team", "support_transfer", "supportteam|talk|to|human|support_transfer|support_team"] or "support" in intent or "transfer" in intent or "human" in intent:
                                     print("[Session] User requested support transfer.")
                                     self.pending_escalation = True
                                     await self.openai_ws.send(json.dumps({
                                         "type": "response.create",
                                         "response": {
                                             "instructions": f"The user asked to be transferred to supportteam. You MUST speak this exact sentence word-for-word and then STOP: {self.transfer_message}",
                                             "tool_choice": "none"
                                         }
                                     }))
                                 else:
                                     await self.openai_ws.send(json.dumps({
                                         "type": "response.create",
                                         "response": {"tool_choice": "auto"}
                                     }))

                        except Exception as e:
                            print(f"[Intent] Tool handling error: {e}")

                    elif name == "search_knowledge_base":
                        try:
                            args = json.loads(args_str)
                            query = args.get("query")
                            print(f"[Search] Searching Solr Database for: {query}")
                            
                            from vector_store import search_knowledge
                            
                            async def do_search():
                                t1 = asyncio.to_thread(search_knowledge, query, limit=4, min_score=0.8)
                                t2 = asyncio.to_thread(self.api_connector.search_external, query)
                                return await asyncio.gather(t1, t2)
                                

                            solr_results, api_result = await run_with_filler(self.openai_ws, do_search(), timeout=1.5)
                            
                            cue = self.verbal_cue
                            
                            # Parse or check if the API result is empty/null/error
                            api_is_empty = False
                            if api_result:
                                stripped = api_result.strip()
                                if stripped in ["{}", "[]", "null", "", "None"]:
                                    api_is_empty = True
                                elif "not found" in stripped.lower():
                                    api_is_empty = True
                            else:
                                api_is_empty = True
                                
                            if api_result and not api_result.startswith("API Error:") and not api_is_empty:
                                # Layer 1: Real-time API
                                confidence = 1.0
                                self._current_layer_id = 1
                                self._current_source = "Real-time API"
                                
                                context = f"[Instruction: You MUST start your response with: {cue}]\n[Layer: 1 | Source: Real-time API | Confidence: {confidence}]\n{api_result}"
                                print(f"[OK] Resolved to: API (Layer 1)")
                                
                            elif solr_results:
                                # Layer 2: Solr Knowledge
                                top_match = solr_results[0]
                                confidence = round(top_match['score'], 2)
                                self._current_layer_id = 2
                                self._current_source = "Solr Knowledge"
                                
                                context = f"[Instruction: You MUST start your response with: {cue}]\n[Layer: 2 | Source: Solr Knowledge | Confidence: {confidence}]\n" + "\n".join([r['content'] for r in solr_results])
                                print(f"[OK] Resolved to: Solr (Layer 2)")
                                
                            else:
                                # Fallback (No specific Layer)
                                self._current_layer_id = None
                                self._current_source = "N/A"
                                context = "No specific information found. Please apologize and offer general help."
                                print(f"[WARN] No source found for query.")
                            
                            # 1. Send the tool result back to OpenAI
                            tool_result = json.dumps({
                                "type": "conversation.item.create",
                                "item": {
                                    "type": "function_call_output",
                                    "call_id": call_id,
                                    "output": context
                                }
                            })
                            await self.openai_ws.send(tool_result)
                            
                            # 2. Trigger a new response now that the AI has the context
                            await self.openai_ws.send(json.dumps({
                                "type": "response.create",
                                "response": {"tool_choice": "auto"}
                            }))
                            
                        except Exception as e:
                            print(f"[Error] Search Error: {e}")
                            traceback.print_exc()

                    elif name == "record_callback_request":
                        try:
                            args = json.loads(args_str)
                            callback_time = args.get("callback_time")
                            callback_number = args.get("callback_number")
                            
                            print(f"[Callback] Recording callback request: {callback_time} for {callback_number}")
                            
                            # Save to file
                            os.makedirs("logs", exist_ok=True)
                            filepath = "logs/callbacks.json"
                            
                            # Save to file
                            filepath = "logs/callbacks.json"
                            callbacks_data = await safe_read_json(filepath, default_value=[])
                                    
                            callbacks_data.append({
                                "timestamp": datetime.now(timezone.utc).isoformat(),
                                "call_sid": self.call_sid,
                                "callback_time": callback_time,
                                "callback_number": callback_number,
                                "summary": self.session_context.summary()
                            })
                            
                            await safe_write_json(filepath, callbacks_data)
                                
                            print(f"[Callback] Saved to {filepath}")
                            
                            # Notify AI that it's done
                            tool_result = json.dumps({
                                "type": "conversation.item.create",
                                "item": {
                                    "type": "function_call_output",
                                    "call_id": call_id,
                                    "output": "Callback request recorded successfully. Please tell the user that we will call them back."
                                }
                            })
                            await self.openai_ws.send(tool_result)
                            
                            # Trigger response
                            await self.openai_ws.send(json.dumps({
                                "type": "response.create",
                                "response": {"tool_choice": "auto"}
                            }))
                            
                        except Exception as e:
                            print(f"[Error] Callback Error: {e}")
                            traceback.print_exc()

                elif msg_type == "error":
                    error = data.get("error", {})
                    print(f"[OpenAI] Error: {error.get('code')}: {error.get('message')}")

        except websockets.exceptions.ConnectionClosed:
            print("[OpenAI] Connection closed")
        except Exception as e:
            print(f"[OpenAI] Handler error: {e}")
            traceback.print_exc()

    # ---- Twilio -> OpenAI message handler ----

    async def handle_twilio_messages(self, twilio_ws):
        """Receive Twilio WebSocket events, forward to OpenAI."""
        try:
            while not self.end_call_requested:
                message = await self._twilio_receive(twilio_ws, timeout=0.1)
                if message is None:
                    continue

                try:
                    data = json.loads(message)
                except json.JSONDecodeError as e:
                    print(f"[Twilio] JSON parse error: {e}")
                    continue

                evt = data.get("event")

                if evt == "connected":
                    print("[Twilio] Connected event received")

                elif evt == "start":
                    start_data = data.get("start", {})
                    self.stream_sid = start_data.get("streamSid") or start_data.get("stream_sid") or data.get("stream_sid")
                    self.call_sid = start_data.get("callSid") or start_data.get("call_sid") or data.get("call_sid") or data.get("callSid")
                    
                    self.session_context.stream_sid = self.stream_sid
                    self.session_context.call_sid = self.call_sid or ""
                    
                    custom_params = start_data.get("customParameters", {})
                    self.session_context.caller_number = (
                        custom_params.get("caller_number") or 
                        start_data.get("from") or 
                        start_data.get("caller_id") or 
                        data.get("from") or 
                        "Unknown"
                    )
                    
                    print(f"[{self.provider.upper()}] Stream started with Stream SID: {self.stream_sid}, Caller: {self.session_context.caller_number}")
                    self._turn_start_timestamp = datetime.now().strftime("%H:%M:%S")
                    
                    self.turn = 1
                    self.user_timestamp_logged = False
                    self.ai_timestamp_logged = False

            
                    # Flush any greeting audio that was buffered before stream_sid arrived
                    if self._greeting_audio_buffer:
                        print(f"[Greeting] Flushing {len(self._greeting_audio_buffer)} buffered greeting audio chunks...")
                        for buffered_audio in self._greeting_audio_buffer:
                            try:
                                if self.provider == "exotel":
                                    msg = json.dumps({"event": "media", "stream_sid": self.stream_sid, "media": {"payload": buffered_audio, "timestamp": int(time.time() * 1000)}})
                                else:
                                    msg = json.dumps({"event": "media", "streamSid": self.stream_sid, "media": {"payload": buffered_audio}})
                                await self._twilio_send(twilio_ws, msg)
                            except Exception as e:
                                print(f"[Greeting] Error flushing buffered audio: {e}")
                        self._greeting_audio_buffer.clear()
                        print("[Greeting] Buffered greeting audio flushed successfully.")

                elif evt == "media":
                    # Update last activity time to reset silence timer
                    self._last_activity_time = time.time()
                    
                    media_data = data.get("media", {})
                    payload = media_data.get("payload")

                    if payload:
                        if not self.user_timestamp_logged:
                            now = datetime.now()
                            timestamp = f"{now.hour:02d}:{now.minute:02d}:{now.second:02d}:{now.microsecond//1000:03d}"
                            self.user_timestamp_logged = True

                        try:
                            # Send base64 u-law directly to OpenAI
                            audio_msg = json.dumps({
                                "type": "input_audio_buffer.append",
                                "audio": payload
                            })
                            await self.openai_ws.send(audio_msg)
                        except Exception as e:
                            print(f"[Twilio] Audio error: {e}")

                elif evt == "mark":
                    mark_name = data.get("mark", {}).get("name")

                elif evt == "stop":
                    print(f"[Twilio] Stream stopped")
                    self.end_call_requested = True
                    break

        except Exception as e:
            print(f"[Twilio] Handler error: {e}")
            traceback.print_exc()
            raise

    async def _translate_to_english(self, text: str) -> str:
        """Translates non-English text to English using GPT-4o-mini."""
        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
                    json={
                        "model": "gpt-4o-mini",
                        "messages": [
                            {"role": "system", "content": "Translate the following text to English. Respond ONLY with the translation. If it is already English, return it as is."},
                            {"role": "user", "content": text}
                        ],
                        "temperature": 0
                    },
                    timeout=5.0
                )
                result = response.json()
                return result['choices'][0]['message']['content'].strip()
        except Exception as e:
            print(f"[Translation] Error: {e}")
            return text
            
    # ---- WebSocket send/receive helpers ----

    async def _twilio_send(self, twilio_ws, payload: str):
        if hasattr(twilio_ws, "send_text"):
            await twilio_ws.send_text(payload)
            return
        result = twilio_ws.send(payload)
        if inspect.isawaitable(result):
            await result

    async def _twilio_receive(self, twilio_ws, timeout: float):
        if hasattr(twilio_ws, "receive_text"):
            try:
                return await asyncio.wait_for(twilio_ws.receive_text(), timeout=timeout)
            except asyncio.TimeoutError:
                return None
            except Exception as e:
                if "disconnect" in type(e).__name__.lower() or "1000" in str(e) or "1001" in str(e):
                    self.end_call_requested = True
                    return None
                raise
        if hasattr(twilio_ws, "receive"):
            return await asyncio.to_thread(twilio_ws.receive, timeout)
        if hasattr(twilio_ws, "recv"):
            try:
                return await asyncio.wait_for(twilio_ws.recv(), timeout=timeout)
            except asyncio.TimeoutError:
                return None
        raise RuntimeError("Unsupported WebSocket interface")

    # ---- Language lock ----

    
    async def _monitor_timeouts(self):
        """Monitors silence and overall call duration."""
        start_time = time.time()
        try:
            while not self.end_call_requested:
                now = time.time()
                # Check absolute max duration
                if now - start_time > self.max_duration:
                    print(f"[Call] Max call duration ({self.max_duration}s) reached. Terminating.")
                    self.end_call_requested = True
                    break
                
                # Check silence (only enforce after the greeting completes)
                if self.greeting_done and now - self._last_activity_time > self.silence_timeout:
                    print(f"[Call] User silence timeout ({self.silence_timeout}s) reached. Terminating.")
                    self.end_call_requested = True
                    break
                    
                await asyncio.sleep(1)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            print(f"[Call] Monitor error: {e}")

    # ---- Task management ----

    async def _cancel_task(self, task):
        if task and not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    async def _delayed_disconnect(self, delay: float):
        """Wait for a few seconds before ending the call to allow audio to finish."""
        await asyncio.sleep(delay)
        self.end_call_requested = True

    def _record_turn(self):
        """Captures the current turn and adds it to the session context."""
        if not self._current_user_transcript and not self._current_ai_transcript:
            return
            
        record = TurnRecord(
            turn=self.turn,
            timestamp=self._turn_start_timestamp or datetime.now().strftime("%H:%M:%S"),
            user_transcript=self._current_user_transcript,
            ai_response=self._current_ai_transcript,
            layer_id=self._current_layer_id,
            data_source=self._current_source
        )
        self.session_context.add_turn(record)
        print(f"[Session] Turn {self.turn} recorded.")

    def is_business_hours(self) -> bool:
        """Checks if the current time is within business hours configured in settings."""
        now = datetime.now()
        
        try:
            with open('settings.json', 'r', encoding='utf-8') as f:
                settings_data = json.load(f)
                business_hours = settings_data.get('business_hours', {})
                start_str = business_hours.get('business_hours_start', "09:00 AM")
                end_str = business_hours.get('business_hours_end', "06:00 PM")
                working_days = business_hours.get('working_days', [0, 1, 2, 3, 4])
        except Exception as e:
            print(f"[BusinessHours] Error loading config, using defaults: {e}")
            start_str = "09:00 AM"
            end_str = "06:00 PM"
            working_days = [0, 1, 2, 3, 4]
            
        # Check if today is a configured working day
        if now.weekday() not in working_days:
            return False
            
        def parse_time(time_str: str):
            time_str = time_str.strip()
            # Try 12-hour AM/PM formats first, then fallback to 24-hour format
            for fmt in ("%I:%M %p", "%I:%M%p", "%H:%M"):
                try:
                    return datetime.strptime(time_str, fmt).time()
                except ValueError:
                    continue
            raise ValueError(f"Time format not recognized: {time_str}")

        try:
            start_t = parse_time(start_str)
            end_t = parse_time(end_str)
            start_time = now.replace(hour=start_t.hour, minute=start_t.minute, second=0, microsecond=0)
            end_time = now.replace(hour=end_t.hour, minute=end_t.minute, second=0, microsecond=0)
        except Exception as e:
            print(f"[BusinessHours] Error parsing hours '{start_str}' / '{end_str}': {e}")
            start_time = now.replace(hour=9, minute=0, second=0, microsecond=0)
            end_time = now.replace(hour=18, minute=0, second=0, microsecond=0)
            
        return start_time <= now <= end_time
      

    async def _handle_after_hours_callback(self):
        """Offers callback scheduling when triggered after business hours."""
        print("[Escalation] Handling after-hours callback offer.")
        
        # Cancel any active response to avoid "conversation_already_has_active_response" error
        await self.openai_ws.send(json.dumps({
            "type": "response.cancel"
        }))
        
        # Instruct the AI to offer callback and capture details
        await self.openai_ws.send(json.dumps({
            "type": "response.create",
            "response": {
                "instructions": (
                    "Our team is currently unavailable as it is after business hours. "
                    "You MUST ask the user if they want to schedule a callback: 'Our team is currently unavailable. Can I schedule a callback for you?' "
                    "If they say yes, capture their preferred callback time and the phone number they want to be called at. "
                    "Once you have both, call the `record_callback_request` tool to save the details."
                ),
                "tool_choice": "auto"
            }
        }))

    async def _trigger_escalation(self):
        """Generates a summary, logs it to a file, and transfers the call to a human agent."""
        print(f"[Escalation] Triggering escalation for call {self.call_sid}")
        await asyncio.sleep(5.0) 
        
        # Check if it is business hours
        if not self.is_business_hours():
            await self._handle_after_hours_callback()
            return
            
        # 1. Generate Summary for file (Clean pure text)
        summary_text = ""
        for t in self.session_context.turns:
            u = t.user_transcript.replace('"', '').replace("'", '').strip()
            a = t.ai_response.replace('"', '').replace("'", '').strip()
            if u:
                summary_text += f"User: {u}. "
            if a:
                summary_text += f"AI: {a}. "
        
        # Generate clean spoken summary for the agent
        spoken_summary = "Conversation summary. "
        recent_turns = self.session_context.turns[-2:] # Last 2 turns
        for t in recent_turns:
            u = t.user_transcript.replace('"', '').replace("'", '').strip()
            a = t.ai_response.replace('"', '').replace("'", '').strip()
            if u:
                spoken_summary += f"User said: {u}. "
            if a:
                spoken_summary += f"AI said: {a}. "
        
        # Escape XML special characters
        spoken_summary = spoken_summary.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        
        # 2. Save Summary to JSON File
        os.makedirs("logs", exist_ok=True)
        filepath = "logs/escalations.json"
        
        # 2. Save Summary to JSON File
        filepath = "logs/escalations.json"
        escalation_data = await safe_read_json(filepath, default_value={})
        
        escalation_data[self.call_sid or "unknown"] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "caller_number": self.session_context.caller_number,
            "summary": summary_text
        }
        
        try:
            await safe_write_json(filepath, escalation_data)
            print(f"[Escalation] Summary saved to {filepath}")
        except Exception as e:
            print(f"[Escalation] Error saving summary: {e}")
            
        # Log escalation event to PostgreSQL database
        if self.call_sid:
            try:
                call_logger.log_call_event(self.call_sid, self.provider, "escalation", f"Call escalated to human agent. Spoken Summary: {spoken_summary}")
            except Exception as e:
                print(f"[Escalation] Error logging escalation event: {e}")
                
        # 3. Transfer Call (Warm Transfer using Twilio Conferences)
        if self.call_sid:
            try:
                from config import TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_PHONE_NUMBER
                from twilio.rest import Client
                
                if TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN:
                    print(f"[Escalation] Initiating transfer to agent number...")
                    client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
                    
                    conference_name = f"Escalation_{self.call_sid}"
                    
                    # Move current caller to conference
                    await asyncio.to_thread(
                        client.calls(self.call_sid).update,
                        twiml=f'<Response><Dial><Conference>{conference_name}</Conference></Dial></Response>'
                    )
                    
                    # Call the agent and join to conference
                    agent_twiml = f"""<?xml version="1.0" encoding="UTF-8"?>
                    <Response>
                    <Say>{spoken_summary}</Say>
                    
                        <Dial>
                            <Conference>{conference_name}</Conference>
                        </Dial>
                    </Response>"""
                    
                    await asyncio.to_thread(
                        client.calls.create,
                        to=AGENT_NUMBER,
                        from_=TWILIO_PHONE_NUMBER,
                        twiml=agent_twiml
                    )
                    
                    print(f"[Escalation] Both parties moved to conference: {conference_name}")
                    self.is_escalated = True
                    self.end_call_requested = True
            except Exception as e:
                print(f"[Escalation] Error during transfer: {e}")
                traceback.print_exc()

    # ---- Cleanup ----

    # ---- Cleanup ----

    async def cleanup(self):
        # Record final turn if anything was buffered
        if self._current_user_transcript or self._current_ai_transcript:
            self._record_turn()
        # Print full session summary
        if self.session_context.turns:
            print(self.session_context.summary())
            
            # Save Transcript to file
            import os
            import json
            os.makedirs("logs/transcripts", exist_ok=True)
            safe_sid = self.call_sid or f"unknown_{int(time.time())}"
            filepath = f"logs/transcripts/{safe_sid}.json"
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(self.session_context.to_dict(), f, indent=4, ensure_ascii=False)
            print(f"[Session] Transcript saved to {filepath}")
            
            # --- Call Logger (Requirement) ---
            try:
                duration = int(time.time() - self.start_time)
                from datetime import datetime, timedelta
                now_dt = datetime.now()
                date_str = now_dt.strftime("%Y-%m-%d")
                end_time_str = now_dt.strftime("%Y-%m-%d %H:%M:%S")
                start_dt = now_dt - timedelta(seconds=duration)
                start_time_str = start_dt.strftime("%Y-%m-%d %H:%M:%S")

                transcript_json = json.dumps(self.session_context.to_dict(), ensure_ascii=False)
                intents_str = ",".join(set(self.detected_intents))
                confidences_str = ",".join(map(str, self.detected_confidences))
                
                sources = [t.data_source for t in self.session_context.turns if t.data_source != "N/A"]
                sources_str = ",".join(set(sources))
                
                outcome = "Escalated" if getattr(self, 'is_escalated', False) else "Completed"
                caller_number = self.session_context.caller_number
                caller_email = getattr(self.session_context, 'caller_email', 'Unknown')
                stream_sid = self.stream_sid
                
                sentiment = "Neutral"
                if outcome == "Escalated":
                    sentiment = "Negative"
                elif outcome == "Completed" and getattr(self, 'off_topic_count', 0) == 0:
                    sentiment = "Positive"
                
                # Construct User Turns and AI Responses JSON representations
                user_turns_dict = {
                    "started_at": self.session_context.started_at,
                    "turns": [
                        {
                            "turn": t.turn,
                            "timestamp": t.timestamp,
                            "user_transcript": t.user_transcript
                        }
                        for t in self.session_context.turns
                    ]
                }
                user_turns_json = json.dumps(user_turns_dict, ensure_ascii=False)
                ai_responses_json = json.dumps([t.ai_response for t in self.session_context.turns], ensure_ascii=False)
                
                layer_ids_list = [str(t.layer_id) for t in self.session_context.turns if t.layer_id is not None]
                layer_ids_str = ",".join(layer_ids_list)
                
                call_logger.log_call(
                    call_sid=self.call_sid,
                    caller_number=caller_number,
                    date=date_str,
                    start_time=start_time_str,
                    end_time=end_time_str,
                    duration=duration,
                    transcript=transcript_json,
                    intents=intents_str,
                    data_sources=sources_str,
                    outcome=outcome,
                    confidence_scores=confidences_str,
                    off_topic_count=getattr(self, 'off_topic_count', 0),
                    sentiment=sentiment,
                    stream_sid=stream_sid,
                    caller_email=caller_email,
                    user_turns=user_turns_json,
                    ai_responses=ai_responses_json,
                    layer_ids=layer_ids_str
                )
            except Exception as e:
                print(f"[Logger] Error logging call: {e}")
                traceback.print_exc()
            
        print("[Call] Handler cleanup complete")
        
        # Immediately disconnect the Twilio call via REST API to ensure no lag
        if self.call_sid and not getattr(self, 'is_escalated', False):
            try:
                from config import TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN
                from twilio.rest import Client
                if TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN:
                    print(f"[Call] Terminating Twilio call {self.call_sid} via API...")
                    client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
                    await asyncio.to_thread(
                        client.calls(self.call_sid).update,
                        status="completed"
                    )
                    print(f"[Call] Successfully sent completed status for {self.call_sid}.")
            except Exception as e:
                print(f"[Call] Failed to terminate Twilio call via API: {e}")

    async def run(self, twilio_ws):
        openai_task = None
        twilio_task = None
        timeout_task = None

        try:
            await self.connect_openai()

                        # Initialise session context with call identifiers
            self.session_context.started_at = datetime.now().strftime("%H:%M:%S")
            openai_task = asyncio.create_task(self.handle_openai_messages(twilio_ws))
            twilio_task = asyncio.create_task(self.handle_twilio_messages(twilio_ws))
            timeout_task = asyncio.create_task(self._monitor_timeouts())

            done, pending = await asyncio.wait(
                {openai_task, twilio_task},
                return_when=asyncio.FIRST_COMPLETED
            )

            for task in done:
                exc = task.exception()
                if exc:
                    raise exc

            self.end_call_requested = True
            for task in pending:
                await self._cancel_task(task)

        except Exception:
            raise
        finally:
            self.end_call_requested = True
            if self.openai_ws:
                with suppress(Exception):
                    await self.openai_ws.close()
            await self._cancel_task(openai_task)
            await self._cancel_task(twilio_task)
            await self._cancel_task(timeout_task)
            await self.cleanup()