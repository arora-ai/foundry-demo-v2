import urllib.request, json
try:
    r = urllib.request.urlopen('http://127.0.0.1:55511/v1/models', timeout=5)
    data = json.loads(r.read())
    for m in data.get('data', []):
        print(f"  {m['id']}")
except Exception as e:
    print(f'Error: {e}')
