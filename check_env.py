from dotenv import load_dotenv
import os
load_dotenv('.env')
endpoint = os.environ.get('AZURE_AI_ENDPOINT','NOT SET')
key = os.environ.get('AZURE_AI_KEY','NOT SET')
model = os.environ.get('PHI_MODEL_NAME','NOT SET')
print(f'Endpoint : {endpoint}')
print(f'Key      : {key[:25]}...' if len(key) > 25 else f'Key: {key}')
print(f'Model    : {model}')
print('Config OK!' if endpoint != 'NOT SET' and key != 'NOT SET' else 'MISSING values!')
