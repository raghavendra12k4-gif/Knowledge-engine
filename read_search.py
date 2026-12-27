import urllib.request, urllib.parse, json
params = urllib.parse.urlencode({"q": "class xi 4th installment", "mode": "hybrid"})
url = "http://localhost:8000/api/search?" + params
with urllib.request.urlopen(url) as resp:
    data = json.loads(resp.read().decode('utf-8'))
print('Query:', data['query'])
print('Mode:', data['mode'])
print('Counts:', data['counts'])
for r in data['results']:
    print(f"  rank={r['rank']} id={r['chunk_id']} score={r['score']:.4f} sources={r['sources']}")
    print(f"    text: {r['text'][:150]}")
