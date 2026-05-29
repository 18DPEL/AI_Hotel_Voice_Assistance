import os
import time
import sys
import io
import logging
import json
from pathlib import Path
import platform
# Set stdout encoding to UTF-8 to support currency symbols (like ₹)
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from dotenv import load_dotenv
load_dotenv()

from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from langchain.agents import create_agent
from config import DATABASE_URL

os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
# Set up logging
logger = logging.getLogger(__name__)

CLIENT_CONFIG_FILE = Path("settings.json")

class DatabaseQueryTool:
    """
    A specialized tool for executing structured SQL queries against the client database.
    Now SMART and Dynamic via settings.json.
    """
    def __init__(self):
        self.config = {}
        self.engine = None
        self.Session = None
        self.cols = []
        self.questions = []
        self.mapping = {}
        
        self.db = None
        self.model = None
        self.toolkit = None
        self.tools = None
        self.agent = None
        
        self.load_client_config()

    def load_client_config(self):
        """Loads client database connection and mapping details from JSON."""
        db_url_to_use = DATABASE_URL
        
        if CLIENT_CONFIG_FILE.exists():
            try:
                with open(CLIENT_CONFIG_FILE, "r") as f:
                    settings_data = json.load(f)
                self.config = settings_data.get("client_database", {})
                
                # Build connection string from JSON parts
                user = self.config.get("user", "postgres")
                password = self.config.get("password", "")
                host = self.config.get("host", "localhost")
                port = self.config.get("port", "5432")
                dbname = self.config.get("dbname", "hotel_booking_system")
                
                from urllib.parse import quote_plus
                safe_password = quote_plus(password)
                
                db_url_to_use = f"postgresql://{user}:{safe_password}@{host}:{port}/{dbname}"
                
                self.engine = create_engine(
                    db_url_to_use,
                    pool_pre_ping=True,
                    pool_size=5,
                    max_overflow=10
                )
                self.Session = sessionmaker(bind=self.engine)
                
                # Setup Dynamic Mappings
                self.cols = self.config.get("columns", [])
                self.questions = self.config.get("questions") or self.config.get("sync_questions") or []
                self.mapping = self._detect_columns(self.cols)
                
                logger.info(f"✅ Smart Dynamic Client DB Initialized. Mapping: {self.mapping}")
            except Exception as e:
                logger.error(f"❌ Failed to load client config or connect: {e}")
                self.engine = create_engine(DATABASE_URL)
                self.Session = sessionmaker(bind=self.engine)
                db_url_to_use = DATABASE_URL
                self.questions = []
        else:
            logger.warning("⚠️ settings.json not found. Using defaults.")
            self.engine = create_engine(DATABASE_URL)
            self.Session = sessionmaker(bind=self.engine)
            db_url_to_use = DATABASE_URL
            self.questions = []
            
        self.init_sql_agent(db_url_to_use)

    def init_sql_agent(self, db_url: str):
        """Initializes SQLDatabase, LangChain SQLDatabaseToolkit and the agent executor."""
        try:
            self.db = SQLDatabase.from_uri(db_url)
            # self.model = ChatOpenAI(model="")
            # self.toolkit = SQLDatabaseToolkit(db=self.db, llm=self.model)
            self.model = ChatGroq(model="qwen/qwen3-32b")
            self.toolkit = SQLDatabaseToolkit(db=self.db, llm=self.model)
            self.tools = self.toolkit.get_tools()
            
            table_name = self.config.get("table_name", "rooms")
            columns_str = ", ".join(self.cols) if self.cols else "all columns"
            
            system_prompt = f"""You are a SQL agent. Use this database schema to query directly:
            Table: {table_name}
            Columns: {columns_str}

            Rules:
            1. Directly query the `{table_name}` table. Do NOT call tools to list tables or check the schema.
            2. For text columns, always use case-insensitive SQL matching (e.g. `LOWER(column) = 'value'`). If a value might be misspelled, use wildcards (like `LIKE '%value%'`) or query distinct values first.
            3. You MUST run the `sql_db_query` tool to get real results. Never guess or hallucinate data.
            4. Provide a direct, natural response. Do NOT mention SQL queries, table names, or database details in your final answer."""

            self.agent = create_agent(
                self.model,
                self.tools,
                system_prompt=system_prompt,
            )
            logger.info(f"✅ SQL Agent initialized for table: {table_name}")
        except Exception as e:
            logger.error(f"❌ Failed to initialize SQL Agent: {e}")
            self.db = None
            self.agent = None

    def _detect_columns(self, cols):
        """Intelligently detects which column does what based on keywords."""
        m = {
            "type": next((c for c in cols if "type" in c.lower()), "room_type"),
            "price": next((c for c in cols if "price" in c.lower()), "price_per_night"),
            "status": next((c for c in cols if "status" in c.lower()), "status"),
            "capacity": next((c for c in cols if "cap" in c.lower()), "capacity"),
            "number": next((c for c in cols if "num" in c.lower()), "room_number")
        }
        return m

    def generate_dynamic_questions(self) -> list[str]:
        """Returns the user configured questions from settings.json."""
        if not self.questions:
            logger.warning("⚠️ No sync questions configured in settings.json.")
        return self.questions

    def perform_bulk_sync(self):
        """Runs dynamic questions through the LLM agent and pushes responses into Solr."""
        if not self.agent:
            logger.error("❌ SQL Agent not initialized. Cannot perform bulk sync.")
            return False
            
        from vector_store import store_document_knowledge
        
        # 1. Generate questions dynamically
        questions = self.generate_dynamic_questions()
        
        qa_results = []
        
        # 2. Query each question against the agent
        for q in questions:
            logger.info(f"Asking SQL Agent: '{q}'")
            try:
                res = self.agent.invoke({"messages": [{"role": "user", "content": q}]})
                if "messages" in res and res["messages"]:
                    answer = res["messages"][-1].content
                else:
                    answer = str(res)
                
                logger.info(f"Agent Answer: {answer}")
                qa_results.append((q, answer))
            except Exception as e:
                logger.error(f"Error running agent query for '{q}': {e}")
                qa_results.append((q, f"Error retrieving answer from database: {e}"))
                
        if not qa_results:
            logger.warning("⚠️ No QA results to sync.")
            return False
            
        # 3. Format combined QA text
        knowledge_text = "--- DATABASE QA KNOWLEDGE BASE ---\n\n"
        for q, a in qa_results:
            knowledge_text += f"Question: {q}\nAnswer: {a}\n\n"
            
        # 4. Store combined QA text to Solr
        store_document_knowledge(knowledge_text, "db_rooms_sync.txt")
        logger.info("✅ Database QA Sync completed successfully.")
        return True

    def full_reset_and_sync(self):
        try:
            from vector_store import clear_synced_knowledge
            clear_synced_knowledge()
            self.perform_bulk_sync()
            return True
        except Exception as e:
            logger.error(f"Failed to perform full reset and sync: {e}")
            return False

query_tool = DatabaseQueryTool()
print(query_tool)


if __name__ == "__main__":
    # Test connection and schema retrieval

    print("\n--- Testing Room Types & Pricing ---")
    types = query_tool.perform_bulk_sync()
    print(types)
    