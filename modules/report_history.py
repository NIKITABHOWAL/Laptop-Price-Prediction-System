import os
import sqlite3
import json
import datetime
import pandas as pd
from .data_loader import get_base_dir

def get_db_path() -> str:
    base = get_base_dir()
    db_dir = os.path.join(base, 'database')
    os.makedirs(db_dir, exist_ok=True)
    return os.path.join(db_dir, 'prediction_history.db')

def init_reports_db():
    db_path = get_db_path()
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS generated_reports (
            report_id TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            company TEXT NOT NULL,
            model_name TEXT NOT NULL,
            processor TEXT NOT NULL,
            ram INTEGER NOT NULL,
            storage INTEGER NOT NULL,
            gpu TEXT NOT NULL,
            predicted_price REAL NOT NULL,
            status TEXT NOT NULL,
            specs_json TEXT NOT NULL,
            pdf_blob BLOB NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

def save_generated_report(
    report_id: str,
    company: str,
    model_name: str,
    processor: str,
    ram: int,
    storage: int,
    gpu: str,
    predicted_price: float,
    specs_dict: dict,
    pdf_bytes: bytes,
    status: str = "Completed"
):
    init_reports_db()
    db_path = get_db_path()
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute('''
        INSERT OR REPLACE INTO generated_reports (
            report_id, timestamp, company, model_name, processor, ram,
            storage, gpu, predicted_price, status, specs_json, pdf_blob
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        report_id, ts, company, model_name, processor, int(ram),
        int(storage), gpu, float(predicted_price), status,
        json.dumps(specs_dict), pdf_bytes
    ))
    conn.commit()
    conn.close()

def get_report_history_df() -> pd.DataFrame:
    init_reports_db()
    db_path = get_db_path()
    conn = sqlite3.connect(db_path)
    query = """
        SELECT report_id, timestamp, company, model_name, processor, ram, storage, gpu, predicted_price, status
        FROM generated_reports
        ORDER BY timestamp DESC
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df

def get_report_pdf_blob(report_id: str) -> bytes:
    init_reports_db()
    db_path = get_db_path()
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT pdf_blob FROM generated_reports WHERE report_id = ?", (report_id,))
    row = cursor.fetchone()
    conn.close()
    if row:
        return row[0]
    return None

def clear_report_history():
    init_reports_db()
    db_path = get_db_path()
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM generated_reports")
    conn.commit()
    conn.close()

