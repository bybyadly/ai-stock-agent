from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sqlalchemy import create_engine

# -----------------------------
# Load AI model
# -----------------------------
model_name = "google/flan-t5-base"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# -----------------------------
# PostgreSQL connection (Supabase)
# -----------------------------
DB_URL = "postgresql://postgres:17301625123Azer@db.ulpjfqlgstxicvrtlmbo.supabase.co:5432/postgres"  # Replace with your Supabase URL
engine = create_engine(DB_URL)

# -----------------------------
# API Setup
# -----------------------------
app = FastAPI(title="Stock AI Agent")

class StockRequest(BaseModel):
    symbol: str
    instruction: str

# -----------------------------
# Query stock data from PostgreSQL
# -----------------------------
def query_stock(symbol):
    if symbol.lower() == "all":
        query = "SELECT * FROM market_data ORDER BY symbol, date ASC;"
    else:
        query = f"SELECT * FROM market_data WHERE symbol = '{symbol}' ORDER BY date ASC;"
    df = pd.read_sql(query, engine)
    return df

# -----------------------------
# AI summarize
# -----------------------------
@app.post("/analyze")
def analyze(data: StockRequest):
    df = query_stock(data.symbol)

    if df.empty:
        return {"response": f"No data found for symbol '{data.symbol}'."}

    summaries = []
    for sym, group in df.groupby("symbol"):
        latest = group.iloc[-1]
        first = group.iloc[0]

        summary_text = f"""
Stock: {sym}
First Date: {first['date']}, First Close: {first['close']}
Last Date: {latest['date']}, Last Close: {latest['close']}
Min Close: {group['close'].min()}, Max Close: {group['close'].max()}, Average Close: {group['close'].mean():.2f}
Total Rows: {len(group)}
"""
        summaries.append(summary_text)

    full_summary = "\n".join(summaries)
    prompt = f"{full_summary}\nInstruction: {data.instruction}"

    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(inputs.input_ids, max_length=500)
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    return {"response": text}

# -----------------------------
# Run server
# -----------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("ai_agent:app", host="0.0.0.0", port=10000)
