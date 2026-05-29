import os
from datetime import datetime
from sqlalchemy import text
from connector import get_db_engine, get_db_session

def init_db():
    """Initializes the PostgreSQL database and creates calls & call_events tables."""
    engine = get_db_engine()
    try:
        with engine.connect() as conn:
            # 1. Create calls table
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS calls (
                    id SERIAL PRIMARY KEY,
                    call_sid VARCHAR(100),
                    stream_sid VARCHAR(100),
                    caller_number VARCHAR(100),
                    caller_email VARCHAR(255),
                    date VARCHAR(10),
                    start_time VARCHAR(100),
                    end_time VARCHAR(100),
                    duration INTEGER,
                    transcript TEXT,
                    intents TEXT,
                    data_sources TEXT,
                    layer_ids TEXT,
                    outcome VARCHAR(100),
                    confidence_scores TEXT,
                    off_topic_count INTEGER,
                    sentiment VARCHAR(50),
                    user_turns TEXT,
                    ai_responses TEXT
                )
            """))
            
            # Ensure columns exist if table was already created
            conn.execute(text("ALTER TABLE calls ADD COLUMN IF NOT EXISTS stream_sid VARCHAR(100)"))
            conn.execute(text("ALTER TABLE calls ADD COLUMN IF NOT EXISTS caller_email VARCHAR(255)"))
            conn.execute(text("ALTER TABLE calls ADD COLUMN IF NOT EXISTS user_turns TEXT"))
            conn.execute(text("ALTER TABLE calls ADD COLUMN IF NOT EXISTS ai_responses TEXT"))
            conn.execute(text("ALTER TABLE calls ADD COLUMN IF NOT EXISTS layer_ids TEXT"))
            conn.execute(text("ALTER TABLE calls ADD COLUMN IF NOT EXISTS date VARCHAR(10)"))
            conn.execute(text("ALTER TABLE calls ADD COLUMN IF NOT EXISTS start_time VARCHAR(100)"))
            conn.execute(text("ALTER TABLE calls ADD COLUMN IF NOT EXISTS end_time VARCHAR(100)"))
            
            # Check and run migration for legacy timestamp column
            check_col = conn.execute(text("""
                SELECT COLUMN_NAME 
                FROM information_schema.columns 
                WHERE table_name = 'calls' AND column_name = 'timestamp'
            """)).fetchone()
            
            if check_col:
                print("[Logger] Migrating existing database rows from 'timestamp' to new columns...")
                try:
                    conn.execute(text("""
                        UPDATE calls 
                        SET 
                            end_time = TO_CHAR(CAST(REPLACE(timestamp, 'T', ' ') AS TIMESTAMP), 'YYYY-MM-DD HH24:MI:SS'),
                            date = SUBSTRING(timestamp FROM 1 FOR 10),
                            start_time = TO_CHAR(CAST(REPLACE(timestamp, 'T', ' ') AS TIMESTAMP) - (COALESCE(duration, 0) || ' seconds')::INTERVAL, 'YYYY-MM-DD HH24:MI:SS')
                        WHERE (date IS NULL OR start_time IS NULL OR end_time IS NULL) AND timestamp IS NOT NULL
                    """))
                    conn.execute(text("DROP INDEX IF EXISTS idx_calls_timestamp"))
                    conn.execute(text("ALTER TABLE calls DROP COLUMN IF EXISTS timestamp"))
                    print("[Logger] Database migration completed successfully.")
                except Exception as ex:
                    print(f"[Logger] Non-critical migration failure: {ex}")
            
            # 2. Create indexes for calls table
            conn.execute(text("CREATE INDEX IF NOT EXISTS idx_calls_call_sid ON calls(call_sid)"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS idx_calls_caller_number ON calls(caller_number)"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS idx_calls_date ON calls(date)"))
            
            # 3. Create call_events table
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS call_events (
                    id SERIAL PRIMARY KEY,
                    call_sid VARCHAR(100) NOT NULL,
                    provider VARCHAR(50) NOT NULL,
                    event_type VARCHAR(50) NOT NULL,
                    details TEXT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """))
            
            # 4. Create indexes for call_events table
            conn.execute(text("CREATE INDEX IF NOT EXISTS idx_events_call_sid ON call_events(call_sid)"))
            conn.commit()
    except Exception as e:
        print(f"[Logger] Database initialization failed: {e}")
 
def log_call(call_sid, caller_number, date, start_time, end_time, duration, transcript, intents, data_sources, outcome, confidence_scores, off_topic_count, sentiment,
             stream_sid=None, caller_email=None, user_turns=None, ai_responses=None, layer_ids=None):
    """Inserts a new call record into the PostgreSQL database."""
    init_db() # Ensure tables exist
    
    session = get_db_session()
    try:
        session.execute(
            text("""
                INSERT INTO calls (call_sid, stream_sid, caller_number, caller_email, date, start_time, end_time, duration, transcript, intents, data_sources, layer_ids, outcome, confidence_scores, off_topic_count, sentiment, user_turns, ai_responses)
                VALUES (:call_sid, :stream_sid, :caller_number, :caller_email, :date, :start_time, :end_time, :duration, :transcript, :intents, :data_sources, :layer_ids, :outcome, :confidence_scores, :off_topic_count, :sentiment, :user_turns, :ai_responses)
            """),
            {
                "call_sid": call_sid,
                "stream_sid": stream_sid,
                "caller_number": caller_number,
                "caller_email": caller_email,
                "date": date,
                "start_time": start_time,
                "end_time": end_time,
                "duration": duration,
                "transcript": transcript,
                "intents": intents,
                "data_sources": data_sources,
                "layer_ids": layer_ids,
                "outcome": outcome,
                "confidence_scores": confidence_scores,
                "off_topic_count": off_topic_count,
                "sentiment": sentiment,
                "user_turns": user_turns,
                "ai_responses": ai_responses
            }
        )
        session.commit()
        print(f"[Logger] Call {call_sid} logged to PostgreSQL database.")
    except Exception as e:
        session.rollback()
        print(f"[Logger] Error logging call to PostgreSQL: {e}")
    finally:
        session.close()

def log_call_event(call_sid, provider, event_type, details=None):
    """Logs a call status webhook event (incoming, answered, ended) to PostgreSQL."""
    init_db()
    session = get_db_session()
    try:
        session.execute(
            text("""
                INSERT INTO call_events (call_sid, provider, event_type, details)
                VALUES (:call_sid, :provider, :event_type, :details)
            """),
            {
                "call_sid": call_sid,
                "provider": provider,
                "event_type": event_type,
                "details": details
            }
        )
        session.commit()
        print(f"[Logger] Event '{event_type}' logged for call {call_sid} ({provider}).")
    except Exception as e:
        session.rollback()
        print(f"[Logger] Error logging event to PostgreSQL: {e}")
    finally:
        session.close()
