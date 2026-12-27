from app.core.db import connect
conn = connect()
# Get chunks around the installment and class areas for doc 22, ordered by ordinal
rows = conn.execute("SELECT id, ordinal, text FROM chunks WHERE document_id = 22 ORDER BY ordinal").fetchall()
for r in rows:
    text = r['text'] or ''
    print(f"ordinal={r['ordinal']} id={r['id']}: {text[:120]}")
conn.close()
