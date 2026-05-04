import aiosqlite
import json
from datetime import datetime
import os

DB_PATH = os.getenv('DB_PATH', 'database/detections.db')

async def init_db():
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute('''
            CREATE TABLE IF NOT EXISTS detections (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp   TEXT NOT NULL,
                input_type  TEXT NOT NULL,
                url         TEXT,
                filename    TEXT,
                phishing_score    REAL,
                deepfake_score    REAL,
                fused_score       REAL,
                threat_level      TEXT,
                phishing_label    TEXT,
                deepfake_label    TEXT,
                raw_result        TEXT
            )
        ''')
        await db.commit()

async def log_detection(input_type, result, url=None, filename=None):
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute('''
            INSERT INTO detections
            (timestamp, input_type, url, filename,
             phishing_score, deepfake_score, fused_score,
             threat_level, phishing_label, deepfake_label, raw_result)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            datetime.now().isoformat(),
            input_type,
            url,
            filename,
            result.get('components', {}).get('phishing', {}).get('score'),
            result.get('components', {}).get('deepfake', {}).get('score'),
            result.get('fused_score'),
            result.get('threat_level'),
            result.get('components', {}).get('phishing', {}).get('label'),
            result.get('components', {}).get('deepfake', {}).get('label'),
            json.dumps(result)
        ))
        await db.commit()

async def get_history(limit=50):
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            'SELECT * FROM detections ORDER BY id DESC LIMIT ?', (limit,)
        ) as cursor:
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]

async def get_stats():
    async with aiosqlite.connect(DB_PATH) as db:
        stats = {}
        async with db.execute('SELECT COUNT(*) FROM detections') as c:
            stats['total'] = (await c.fetchone())[0]
        async with db.execute(
            "SELECT COUNT(*) FROM detections WHERE threat_level IN ('HIGH','CRITICAL')"
        ) as c:
            stats['high_threats'] = (await c.fetchone())[0]
        async with db.execute(
            "SELECT AVG(fused_score) FROM detections"
        ) as c:
            avg = (await c.fetchone())[0]
            stats['avg_score'] = round(avg, 1) if avg else 0
        return stats