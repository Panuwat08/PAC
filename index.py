import requests

question = "สวัสดีคุณคือใคร"

response = requests.post(
    'http://localhost:11434/api/generate',
    json={
        'model': 'llama3',
        'prompt': question,
        'stream': False
    }
)

answer = response.json().get('response', '')
print("คำตอบ:", answer)