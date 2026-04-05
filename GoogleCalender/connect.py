import datetime
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

SCOPES = ["https://www.googleapis.com/auth/calendar.readonly"]

BASE_DIR = Path(__file__).resolve().parent
TOKEN_FILE = BASE_DIR / "token.json"


def _find_client_secret_file() -> Path:
    client_secret_files = sorted(BASE_DIR.glob("client_secret*.json"))
    if not client_secret_files:
        raise FileNotFoundError(
            f"No client_secret*.json file found in {BASE_DIR}"
        )
    return client_secret_files[0]


def _load_credentials() -> Credentials:
    creds = None

    if TOKEN_FILE.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN_FILE), SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                str(_find_client_secret_file()), SCOPES
            )
            creds = flow.run_local_server(port=0)

        TOKEN_FILE.write_text(creds.to_json(), encoding="utf-8")

    return creds


def get_upcoming_events(max_results: int = 10):
    creds = _load_credentials()
    service = build("calendar", "v3", credentials=creds)
    now = datetime.datetime.now(datetime.UTC).isoformat()

    events_result = service.events().list(
        calendarId="primary",
        timeMin=now,
        maxResults=max_results,
        singleEvents=True,
        orderBy="startTime",
    ).execute()

    events = events_result.get("items", [])
    normalized = []
    for event in events:
        start = event.get("start", {}).get("dateTime") or event.get("start", {}).get("date")
        end = event.get("end", {}).get("dateTime") or event.get("end", {}).get("date")
        normalized.append(
            {
                "summary": event.get("summary", "(No title)"),
                "start": start,
                "end": end,
                "location": event.get("location", ""),
                "description": event.get("description", ""),
            }
        )

    return normalized


def format_events_for_prompt(events) -> str:
    if not events:
        return "No upcoming events found in primary Google Calendar."

    lines = ["Upcoming Google Calendar events:"]
    for idx, event in enumerate(events, start=1):
        lines.append(f"{idx}. {event['summary']}")
        lines.append(f"   Start: {event['start']}")
        lines.append(f"   End: {event['end']}")
        if event.get("location"):
            lines.append(f"   Location: {event['location']}")
    return "\n".join(lines)


if __name__ == "__main__":
    for e in get_upcoming_events(10):
        print(e["summary"], e["start"])