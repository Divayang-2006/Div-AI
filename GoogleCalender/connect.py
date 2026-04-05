import datetime
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow, WSGITimeoutError
from googleapiclient.discovery import build

SCOPES = [
    "https://www.googleapis.com/auth/calendar.readonly",
    "https://www.googleapis.com/auth/tasks",
]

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

        # If token was issued before scope changes, force one-time re-auth.
        token_scopes = set(creds.scopes or [])
        required_scopes = set(SCOPES)
        if not required_scopes.issubset(token_scopes):
            creds = None

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                str(_find_client_secret_file()), SCOPES
            )

            # First try local callback flow. If it times out (common on restricted
            # environments), fall back to console flow so auth can complete manually.
            try:
                creds = flow.run_local_server(
                    port=0,
                    open_browser=True,
                    authorization_prompt_message=(
                        "Open this URL in your browser to authorize:\n{url}"
                    ),
                    success_message=(
                        "Authentication complete. You can close this tab and return to the app."
                    ),
                    timeout_seconds=180,
                )
            except WSGITimeoutError:
                print(
                    "Local OAuth callback timed out. Falling back to console auth..."
                )
                creds = flow.run_console(
                    authorization_prompt_message=(
                        "Open this URL in your browser to authorize:\n{url}"
                    )
                )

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


def get_tasks(max_results: int = 10, tasklist_id: str = "@default"):
    creds = _load_credentials()
    service = build("tasks", "v1", credentials=creds)

    response = service.tasks().list(
        tasklist=tasklist_id,
        maxResults=max_results,
        showCompleted=True,
        showHidden=False,
    ).execute()

    items = response.get("items", [])
    normalized = []
    for task in items:
        normalized.append(
            {
                "id": task.get("id", ""),
                "title": task.get("title", "(No title)"),
                "status": task.get("status", "needsAction"),
                "due": task.get("due", ""),
                "updated": task.get("updated", ""),
                "notes": task.get("notes", ""),
            }
        )
    return normalized


def update_task(
    task_id: str,
    tasklist_id: str = "@default",
    title: str | None = None,
    notes: str | None = None,
    due: str | None = None,
    status: str | None = None,
):
    if not task_id:
        raise ValueError("task_id is required")

    creds = _load_credentials()
    service = build("tasks", "v1", credentials=creds)

    body = service.tasks().get(tasklist=tasklist_id, task=task_id).execute()

    if title is not None:
        body["title"] = title
    if notes is not None:
        body["notes"] = notes
    if due is not None:
        body["due"] = due
    if status is not None:
        if status not in ("needsAction", "completed"):
            raise ValueError("status must be 'needsAction' or 'completed'")
        body["status"] = status

    updated = service.tasks().update(
        tasklist=tasklist_id,
        task=task_id,
        body=body,
    ).execute()

    return {
        "id": updated.get("id", ""),
        "title": updated.get("title", "(No title)"),
        "status": updated.get("status", "needsAction"),
        "due": updated.get("due", ""),
        "updated": updated.get("updated", ""),
        "notes": updated.get("notes", ""),
    }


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


def format_tasks_for_prompt(tasks) -> str:
    if not tasks:
        return "No tasks found in default Google Tasks list."

    lines = ["Google Tasks items:"]
    for idx, task in enumerate(tasks, start=1):
        lines.append(f"{idx}. {task['title']}")
        lines.append(f"   ID: {task['id']}")
        lines.append(f"   Status: {task['status']}")
        if task.get("due"):
            lines.append(f"   Due: {task['due']}")
        if task.get("updated"):
            lines.append(f"   Updated: {task['updated']}")
        if task.get("notes"):
            lines.append(f"   Notes: {task['notes']}")
    return "\n".join(lines)


if __name__ == "__main__":
    for e in get_upcoming_events(10):
        print(e["summary"], e["start"])