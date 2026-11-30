import os
import sqlite3
from datetime import datetime
import pandas as pd
from .data_loader import get_base_dir

def get_db_path() -> str:
    """
    Get the SQLite database path, auto-creating the directory if needed.
    """
    base = get_base_dir()
    db_dir = os.path.join(base, 'database')
    os.makedirs(db_dir, exist_ok=True)
    return os.path.join(db_dir, 'prediction_history.db')

def init_db():
    """
    Initialize SQLite database schema for prediction history.
    """
    db_path = get_db_path()
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            company TEXT NOT NULL,
            processor TEXT NOT NULL,
            ram INTEGER NOT NULL,
            storage INTEGER NOT NULL,
            gpu TEXT NOT NULL,
            screen_resolution TEXT NOT NULL,
            memory TEXT NOT NULL,
            operating_system TEXT NOT NULL,
            predicted_price REAL NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

def log_prediction(
    company: str,
    processor: str,
    ram: int,
    storage: int,
    gpu: str,
    screen_resolution: str,
    memory: str,
    operating_system: str,
    predicted_price: float
):
    """
    Log an individual user prediction with ISO timestamp.
    """
    init_db()
    db_path = get_db_path()
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute('''
        INSERT INTO prediction_history (
            timestamp, company, processor, ram, storage, gpu,
            screen_resolution, memory, operating_system, predicted_price
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        ts, company, processor, int(ram), int(storage), gpu,
        screen_resolution, memory, operating_system, float(predicted_price)
    ))
    conn.commit()
    conn.close()

def get_history_df() -> pd.DataFrame:
    """
    Retrieve all historical prediction records in reverse chronological order.
    """
    init_db()
    db_path = get_db_path()
    conn = sqlite3.connect(db_path)
    query = "SELECT * FROM prediction_history ORDER BY id DESC"
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df

def clear_prediction_history():
    """
    Purge all historical records from the SQLite database.
    """
    init_db()
    db_path = get_db_path()
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM prediction_history")
    conn.commit()
    conn.close()

