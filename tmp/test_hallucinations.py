"""Test chatbot for citation/URL stripping and hallucination."""
import requests, time, sys

BASE = "http://localhost:8000"

login = requests.post(f"{BASE}/auth/login", json={"email": "test@test.com", "password": "test1234"})
if login.status_code != 200:
    login = requests.post(f"{BASE}/auth/signup", json={"email": "test@test.com", "password": "test1234", "full_name": "Test User"})
token = login.json().get("access_token", "")
headers = {"Authorization": f"Bearer {token}"}

queries = [
    ("SCHOLARSHIP", "How to apply for the Kerala State Scholarship Scheme?"),
    ("BUSINESS", "I am trying to start a small scale business how will the government help me and if the governmment does something how can i avail that?"),
]

for label, query in queries:
    print(f"\n[{label}] Query: {query}")
    r = requests.post(f"{BASE}/chat/query", json={"query": query}, headers=headers)
    d = r.json()
    ans = d.get("answer", "")
    print(f"Success={d.get('success')}")
    print("Answer:")
    print("-" * 40)
    print(ans)
    print("-" * 40)
    sys.stdout.flush()
    time.sleep(3)
