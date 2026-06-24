from dotenv import load_dotenv
import os

load_dotenv()

print("✅ OPENAI_API_KEY 已配置:", bool(os.getenv("OPENAI_API_KEY")))
print("✅ OPENAI_API_BASE:", os.getenv("OPENAI_API_BASE"))
