from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
import datetime
from pathlib import Path

SCOPES = ['https://www.googleapis.com/auth/calendar.readonly']

base_dir = Path(__file__).resolve().parent
client_secret_files = sorted(base_dir.glob('client_secret*.json'))
if not client_secret_files:
    raise FileNotFoundError(
        f'No client_secret*.json file found in {base_dir}'
    )

flow = InstalledAppFlow.from_client_secrets_file(
    str(client_secret_files[0]), SCOPES)

creds = flow.run_local_server(port=0)

service = build('calendar', 'v3', credentials=creds)

now = datetime.datetime.now(datetime.UTC).isoformat() + 'Z'

events_result = service.events().list(
    calendarId='primary',
    timeMin=now,
    maxResults=10,
    singleEvents=True,
    orderBy='startTime'
).execute()

events = events_result.get('items', [])

for event in events:
    print(event['summary'], event['start'])