# Office Booking Assistant

A command-line meeting-room booking assistant built with LangChain, LangGraph, and the OpenAI API. It can find rooms, manage bookings, and remember employee preferences between chats.

## Features

- Find available rooms by date, time, group size, and required equipment.
- Create, list, and cancel employee bookings.
- Enforce weekday, office-hour (09:00–18:00), room-capacity, booking-duration (up to 3 hours), room-conflict, and per-employee daily booking rules.
- Store chat checkpoints and long-term employee preferences in local SQLite databases.
- Run example conversations for employees `E101` and `E103`.

## Sample output

[`sample_run_output.txt`](./sample_run_output.txt) contains an anonymized copy of the demo output. Employee IDs, names, room names, meeting titles, booking IDs, and dates have been replaced with fictional values before publication.

## Requirements

- Python 3.10 or later
- An OpenAI API key

Install the Python dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install langchain langchain-openai langgraph langgraph-checkpoint-sqlite python-dotenv
```

## Local configuration

Create local config files from the examples:

```powershell
Copy-Item .env.example .env
Copy-Item employees.example.json employees.json
```

Then replace the placeholder value in `.env` with your OpenAI API key. The employee example uses demo identities for IDs `E101` and `E103`; update them with appropriate local test details if needed.

Room definitions are in `rooms.json`. Booking records are stored in `bookings.json`; chat checkpoints and long-term preferences are stored in `chat_memory.db` and `long_term_memory.db`. Keep `.env`, `employees.json`, booking records, databases, and raw logs local; they may contain credentials or personal data and are not included in this repository.

## Run

From the project directory, run:

```powershell
python v3_office_booking_assistant.py
```

The script runs the sample conversations and prints tool calls, responses, and the resulting bookings.

> **Warning:** The demo startup code clears `bookings.json` and the SQLite chat and preference stores before running. Back up any local data you need before launching the script.
