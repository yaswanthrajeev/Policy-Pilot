"""Test chatbot with new model - clean output."""
import requests, time, sys

BASE = "http://localhost:8000"

login = requests.post(f"{BASE}/auth/login", json={"email": "test@test.com", "password": "test1234"})
if login.status_code != 200:
    login = requests.post(f"{BASE}/auth/signup", json={"email": "test@test.com", "password": "test1234", "full_name": "Test User"})
token = login.json().get("access_token", "")
headers = {"Authorization": f"Bearer {token}"}

queries = [
    ("GREETING", "hi"),
    ("CASUAL", "help me"),
    ("THANKS", "thank you"),
    ("POLICY", "agricultural policies in India"),
]

for label, query in queries:
    r = requests.post(f"{BASE}/chat/query", json={"query": query}, headers=headers)
    d = r.json()
    ans = d["answer"][:250].replace("\n", " ")
    print(f"[{label}] success={d['success']} | {ans}")
    sys.stdout.flush()
    time.sleep(3)
