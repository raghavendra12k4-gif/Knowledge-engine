from app.core.db import connect
conn = connect()
rows = conn.execute('SELECT id, embed_model, text FROM chunks WHERE document_id = 22 LIMIT 3').fetchall()
for r in rows:
    print('id:', r['id'], 'embed_model:', r['embed_model'], 'text_preview:', (r['text'] or '')[:100])
print('---')
installment_rows = conn.execute("SELECT id, text FROM chunks WHERE document_id = 22 AND text LIKE '%installment%'").fetchall()
print('Installment chunks in doc 22:', len(installment_rows))
for r in installment_rows:
    print('id:', r['id'], 'text:', r['text'][:200])
print('---')
xi_rows = conn.execute("SELECT id, text FROM chunks WHERE document_id = 22 AND text LIKE '%Class XI%'").fetchall()
print('Class XI chunks in doc 22:', len(xi_rows))
for r in xi_rows:
    print('id:', r['id'], 'text:', r['text'][:200])
conn.close()
