#!/usr/bin/env python3
"""Fetch ARTT tasks and print a morning briefing."""
import json
import os
import urllib.request
from datetime import datetime, timedelta, timezone
from urllib.error import HTTPError

HOST = os.environ.get(
    "TASK_TRACKER_HOST",
    "task-tracker-kg1cidjdx-jason-benway-s-projects.vercel.app",
)
API_KEY = os.environ.get("TASK_TRACKER_API_KEY", "")
if not API_KEY:
    raise SystemExit("TASK_TRACKER_API_KEY is not set (see .env.example)")
URL = f"https://{HOST}/api/tasks"

req = urllib.request.Request(URL, headers={
    "X-API-Key": API_KEY,
    "Accept": "application/json",
})

try:
    with urllib.request.urlopen(req) as resp:
        tasks = json.load(resp)
except HTTPError as e:
    body = e.read().decode("utf-8", "replace")
    print(f"HTTP {e.code}: {body}")
    raise SystemExit(1)

# Filter incomplete (case-insensitive; anything not COMPLETED is incomplete)
incomplete = [t for t in tasks if str(t.get("status", "")).strip().upper() != "COMPLETED"]

now = datetime.now(timezone.utc)
today = now.date()
week_later = today + timedelta(days=7)

today_priorities = []
upcoming = []
backlog = []

for t in incomplete:
    dd = t.get("due_date")
    due = None
    if dd:
        try:
            due_str = dd.replace("Z", "+00:00") if dd.endswith("Z") else dd
            due = datetime.fromisoformat(due_str).date()
        except Exception:
            due = None

    item = {
        "title": t.get("title", "Untitled"),
        "category": t.get("category", "").upper(),
        "priority": t.get("priority", "").upper(),
        "due": due.isoformat() if due else None,
    }

    if due and due <= today:
        today_priorities.append(item)
    elif due and today < due <= week_later:
        upcoming.append(item)
    elif not due and item["priority"] == "HIGH":
        backlog.append(item)

# Sort by due date, then priority
def sort_key(item):
    return (item.get("due") or "9999-12-31", item.get("priority") or "")

today_priorities.sort(key=sort_key)
upcoming.sort(key=sort_key)
backlog.sort(key=lambda x: x["category"])

lines = []
lines.append("Good morning! Here's your task briefing for today.\n")

if today_priorities:
    lines.append("**Today's Priorities**")
    for item in today_priorities:
        cat = item["category"]
        pr = item["priority"]
        due = item["due"]
        lines.append(f"- {item['title']} ({cat}, {pr}) — due {due}")
    lines.append("")
else:
    lines.append("**Today's Priorities:** Nothing overdue or due today. 🎉\n")

if upcoming:
    lines.append("**Upcoming This Week**")
    for item in upcoming:
        cat = item["category"]
        pr = item["priority"]
        due = item["due"]
        lines.append(f"- {item['title']} ({cat}, {pr}) — due {due}")
    lines.append("")
else:
    lines.append("**Upcoming This Week:** No deadlines in the next 7 days.\n")

if backlog:
    lines.append("**General Backlog (High Priority)**")
    for item in backlog:
        cat = item["category"]
        lines.append(f"- {item['title']} ({cat})")
    lines.append("")

if not incomplete:
    lines = ["Your slate is clean for today! ☀️"]

print("\n".join(lines))

# Also emit raw count for debugging
print(f"\nTotal tasks: {len(tasks)} | Incomplete: {len(incomplete)}")
