# search/indexer.py
import logging
import json
from pathlib import Path
import sqlite3
from typing import Optional

from app.settings import settings
from app.schemas.page_output import PageOutput

log = logging.getLogger(__name__)

def _ensure_sqlite():
    """Create SQLite table with FTS5 support."""
    db_path = Path(settings.SQLITE_DB_PATH)
    conn = sqlite3.connect(str(db_path))
    
    # Create main table if it doesn't exist
    conn.execute('''
        CREATE TABLE IF NOT EXISTS pages (
            doc_id TEXT,
            page_number INTEGER,
            content TEXT,
            PRIMARY KEY (doc_id, page_number)
        )
    ''')
    
    # Create FTS5 virtual table if it doesn't exist
    conn.execute('''
        CREATE VIRTUAL TABLE IF NOT EXISTS pages_fts 
        USING fts5(doc_id, page_number, content)
    ''')
    
    conn.commit()
    return conn

def index_page(page: PageOutput) -> None:
    """Store page in SQLite with FTS5 indexing."""
    content = json.dumps(page.model_dump(), ensure_ascii=False)
    doc_id = "doc"  # You might want to make this configurable
    
    conn = _ensure_sqlite()
    
    try:
        # Insert/update main table
        conn.execute(
            "INSERT OR REPLACE INTO pages (doc_id, page_number, content) VALUES (?, ?, ?)",
            (doc_id, page.page_number, content)
        )
        
        # Insert/update FTS table
        conn.execute(
            "INSERT OR REPLACE INTO pages_fts (doc_id, page_number, content) VALUES (?, ?, ?)",
            (doc_id, page.page_number, content)
        )
        
        conn.commit()
        log.debug(f"Indexed page {page.page_number} in SQLite FTS5")
    except Exception as e:
        log.error(f"Failed to index page: {e}")
        conn.rollback()
    finally:
        conn.close()
