import json
import os
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Optional
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.tools import ToolRuntime
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.sqlite import SqliteStore

load_dotenv(override=True)

# =====================================================================
# STEP 1: Configuration, Context & Data Helpers
# =====================================================================
ROOMS_FILE = "rooms.json"
EMPLOYEES_FILE = "employees.json"
BOOKINGS_FILE = "bookings.json"
CHAT_DB_FILE = "chat_memory.db"
LONG_TERM_DB_FILE = "long_term_memory.db"

MAX_STEPS = 10
CURRENT_EMPLOYEE = "E101"


@dataclass
class Context:
    user_id: str


def load_json(filepath: str, default):
    if not os.path.exists(filepath):
        return default
    with open(filepath, "r", encoding="utf-8") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return default


def save_json(filepath: str, data) -> None:
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def parse_time_to_minutes(time_str: str) -> Optional[int]:
    """Converts 'HH:MM' 24-hour string into minutes since midnight."""
    try:
        dt = datetime.strptime(time_str.strip(), "%H:%M")
        return dt.hour * 60 + dt.minute
    except ValueError:
        return None


def parse_date(date_str: str) -> Optional[date]:
    """Converts 'YYYY-MM-DD' string into a date object."""
    try:
        return datetime.strptime(date_str.strip(), "%Y-%m-%d").date()
    except ValueError:
        return None


def has_time_overlap(start1: int, end1: int, start2: int, end2: int) -> bool:
    """Returns True if two intervals [start1, end1) and [start2, end2) overlap."""
    return start1 < end2 and start2 < end1


# =====================================================================
# STEP 2: Define Tools (4 Booking Tools + 2 Long-Term Memory Tools)
# =====================================================================
@tool(parse_docstring=True)
def find_free_rooms(
    date: str,
    start_time: str,
    end_time: str,
    people: int,
    equipment: str = "",
) -> dict:
    """Find meeting rooms that fit the group size, have the required equipment, and are free in the requested time slot.

    Args:
        date: Booking date in YYYY-MM-DD format (e.g. '2026-11-30').
        start_time: Start time in 24-hour HH:MM format (e.g. '14:00').
        end_time: End time in 24-hour HH:MM format (e.g. '16:00').
        people: Number of people attending the meeting.
        equipment: Optional comma-separated required equipment (e.g. 'projector, whiteboard'). Leave empty if none needed.
    """
    parsed_date = parse_date(date)
    if not parsed_date:
        return {"status": "error", "message": "Invalid date format. Use YYYY-MM-DD."}

    if parsed_date.weekday() >= 5:
        return {"status": "error", "message": "Rooms can only be booked on weekdays (Monday to Friday)."}

    start_min = parse_time_to_minutes(start_time)
    end_min = parse_time_to_minutes(end_time)
    if start_min is None or end_min is None:
        return {"status": "error", "message": "Invalid time format. Use 24-hour HH:MM (e.g. '14:00')."}

    if start_min >= end_min:
        return {"status": "error", "message": "Start time must be before end time."}

    if start_min < 9 * 60 or end_min > 18 * 60:
        return {"status": "error", "message": "Bookings are only allowed between 09:00 and 18:00."}

    if (end_min - start_min) > 180:
        return {"status": "error", "message": "A booking can be at most 3 hours (180 minutes)."}

    rooms = load_json(ROOMS_FILE, {})
    bookings = load_json(BOOKINGS_FILE, [])

    required_eq = [item.strip().lower() for item in equipment.split(",") if item.strip()]
    available_rooms = []

    for room_name, details in rooms.items():
        if details.get("capacity", 0) < people:
            continue

        room_eq = [eq.lower() for eq in details.get("equipment", [])]
        if not all(req in room_eq for req in required_eq):
            continue

        conflict = False
        for b in bookings:
            if b.get("status") == "active" and b.get("room") == room_name and b.get("date") == date:
                b_start = parse_time_to_minutes(b["start_time"])
                b_end = parse_time_to_minutes(b["end_time"])
                if b_start is not None and b_end is not None and has_time_overlap(start_min, end_min, b_start, b_end):
                    conflict = True
                    break

        if not conflict:
            available_rooms.append({
                "room": room_name,
                "capacity": details["capacity"],
                "floor": details["floor"],
                "equipment": details["equipment"],
            })

    if not available_rooms:
        return {
            "status": "error",
            "message": f"No free rooms found on {date} from {start_time} to {end_time} for {people} people with equipment: '{equipment}'.",
        }

    return {"status": "success", "available_rooms": available_rooms}


@tool(parse_docstring=True)
def get_my_bookings(employee_id: str) -> dict:
    """Retrieve all active bookings belonging to a specific employee.

    Args:
        employee_id: The employee's ID (e.g. 'E101').
    """
    employees = load_json(EMPLOYEES_FILE, {})
    if employee_id not in employees:
        return {"status": "error", "message": f"Employee ID '{employee_id}' does not exist."}

    bookings = load_json(BOOKINGS_FILE, [])
    my_active = [
        b for b in bookings
        if b.get("employee_id") == employee_id and b.get("status") == "active"
    ]

    return {
        "status": "success",
        "employee_id": employee_id,
        "count": len(my_active),
        "bookings": my_active,
    }


@tool(parse_docstring=True)
def book_room(
    employee_id: str,
    room: str,
    date: str,
    start_time: str,
    end_time: str,
    people: int,
    title: str,
) -> dict:
    """Validate all company booking rules and create a new meeting room booking.

    Args:
        employee_id: The ID of the employee making the booking (e.g. 'E101').
        room: Exact name of the meeting room (e.g. 'Kaveri').
        date: Booking date in YYYY-MM-DD format (e.g. '2026-11-30').
        start_time: Start time in 24-hour HH:MM format (e.g. '14:00').
        end_time: End time in 24-hour HH:MM format (e.g. '16:00').
        people: Number of people attending the meeting.
        title: Short title or purpose of the meeting (e.g. 'Sprint Review').
    """
    rooms = load_json(ROOMS_FILE, {})
    employees = load_json(EMPLOYEES_FILE, {})
    bookings = load_json(BOOKINGS_FILE, [])

    # Rule 1: The room and the employee exist
    if employee_id not in employees:
        return {"status": "error", "message": f"Rule 1 failed: Employee '{employee_id}' does not exist."}

    matched_room = next((r for r in rooms if r.lower() == room.strip().lower()), None)
    if not matched_room:
        return {
            "status": "error",
            "message": f"Rule 1 failed: Room '{room}' does not exist. Valid rooms: {list(rooms.keys())}.",
        }

    # Rule 2: People <= room capacity
    capacity = rooms[matched_room]["capacity"]
    if people <= 0 or people > capacity:
        return {
            "status": "error",
            "message": f"Rule 2 failed: {people} people cannot fit in {matched_room} (max capacity: {capacity}).",
        }

    # Rule 3: Weekdays only, between 9:00 and 18:00, and start is before end
    parsed_date = parse_date(date)
    if not parsed_date:
        return {"status": "error", "message": "Rule 3 failed: Invalid date format. Use YYYY-MM-DD."}

    if parsed_date.weekday() >= 5:
        return {
            "status": "error",
            "message": f"Rule 3 failed: {date} is a weekend. Bookings are allowed on weekdays only (Mon-Fri).",
        }

    start_min = parse_time_to_minutes(start_time)
    end_min = parse_time_to_minutes(end_time)
    if start_min is None or end_min is None:
        return {"status": "error", "message": "Rule 3 failed: Invalid time format. Use 24-hour HH:MM."}

    if start_min >= end_min:
        return {"status": "error", "message": "Rule 3 failed: Start time must be strictly before end time."}

    if start_min < 9 * 60 or end_min > 18 * 60:
        return {
            "status": "error",
            "message": "Rule 3 failed: Bookings must be within office hours (09:00 to 18:00).",
        }

    # Rule 4: A booking is at most 3 hours
    if (end_min - start_min) > 180:
        return {
            "status": "error",
            "message": "Rule 4 failed: Maximum booking duration is 3 hours.",
        }

    # Rule 5: No overlap with another active booking in the same room
    for b in bookings:
        if b.get("status") == "active" and b.get("room") == matched_room and b.get("date") == date:
            b_start = parse_time_to_minutes(b["start_time"])
            b_end = parse_time_to_minutes(b["end_time"])
            if b_start is not None and b_end is not None and has_time_overlap(start_min, end_min, b_start, b_end):
                return {
                    "status": "error",
                    "message": (
                        f"Rule 5 failed: {matched_room} is already booked on {date} "
                        f"from {b['start_time']} to {b['end_time']} (Booking ID: {b['booking_id']})."
                    ),
                }

    # Rule 6: An employee can hold at most 2 active bookings per day
    emp_day_bookings = [
        b for b in bookings
        if b.get("status") == "active" and b.get("employee_id") == employee_id and b.get("date") == date
    ]
    if len(emp_day_bookings) >= 2:
        return {
            "status": "error",
            "message": f"Rule 6 failed: Employee {employee_id} already has 2 active bookings on {date}.",
        }

    next_num = 1001 + len(bookings)
    new_booking = {
        "booking_id": f"B-{next_num}",
        "room": matched_room,
        "employee_id": employee_id,
        "date": date,
        "start_time": start_time,
        "end_time": end_time,
        "people": people,
        "title": title.strip() or "Team Meeting",
        "status": "active",
    }

    bookings.append(new_booking)
    save_json(BOOKINGS_FILE, bookings)

    return {
        "status": "success",
        "message": "Room booked successfully.",
        "booking": new_booking,
    }


@tool(parse_docstring=True)
def cancel_booking(employee_id: str, booking_id: str) -> dict:
    """Cancel an existing active meeting room booking for the employee who owns it.

    Args:
        employee_id: The ID of the employee requesting cancellation (e.g. 'E101').
        booking_id: The unique booking identifier to cancel (e.g. 'B-1001').
    """
    bookings = load_json(BOOKINGS_FILE, [])

    target = next((b for b in bookings if b.get("booking_id", "").upper() == booking_id.strip().upper()), None)

    # Rule 7: The booking exists and is still active
    if not target:
        return {"status": "error", "message": f"Rule 7 failed: Booking '{booking_id}' does not exist."}

    if target.get("status") != "active":
        return {
            "status": "error",
            "message": f"Rule 7 failed: Booking '{booking_id}' is already {target.get('status')}.",
        }

    # Rule 8: An employee can cancel only their own booking
    if target.get("employee_id") != employee_id:
        return {
            "status": "error",
            "message": (
                f"Rule 8 failed: Employee '{employee_id}' cannot cancel booking '{booking_id}' "
                f"because it belongs to '{target.get('employee_id')}'."
            ),
        }

    target["status"] = "cancelled"
    save_json(BOOKINGS_FILE, bookings)

    return {
        "status": "success",
        "message": f"Booking {target['booking_id']} has been cancelled.",
        "booking": target,
    }


@tool(parse_docstring=True)
def save_memory(
    fact_name: str,
    fact_value: str,
    runtime: ToolRuntime[Context],
) -> dict:
    """Save a long-term personal preference or fact about the logged-in employee across chats.

    Args:
        fact_name: Short snake_case key describing the preference (e.g. 'usual_room').
        fact_value: The preference value to remember (e.g. 'Kaveri').
    """
    user_id = runtime.context.user_id
    runtime.store.put((user_id, "memories"), fact_name.strip().lower(), {"value": fact_value.strip()})
    return {
        "status": "success",
        "message": f"Saved memory '{fact_name}' = '{fact_value}' for user {user_id}.",
    }


@tool(parse_docstring=True)
def get_memories(runtime: ToolRuntime[Context]) -> dict:
    """Retrieve all saved long-term preferences and facts for the logged-in employee."""
    user_id = runtime.context.user_id
    items = runtime.store.search((user_id, "memories"))
    if not items:
        return {
            "status": "empty",
            "message": "Nothing saved for this user yet.",
            "memories": {},
        }

    memories = {item.key: item.value.get("value") for item in items}
    return {
        "status": "success",
        "memories": memories,
    }


TOOLS = [
    find_free_rooms,
    get_my_bookings,
    book_room,
    cancel_booking,
    save_memory,
    get_memories,
]


# =====================================================================
# STEP 3: System Prompt Builder
# =====================================================================
def build_system_prompt(employee_id: str) -> str:
    employees = load_json(EMPLOYEES_FILE, {})
    emp_info = employees.get(employee_id, {"name": "Unknown", "team": "Unknown", "role": "employee"})
    today_obj = date.today()
    today_str = f"{today_obj.isoformat()} ({today_obj.strftime('%A')})"

    upcoming_days = "\n".join(
        f"  - {(today_obj + timedelta(days=i)).isoformat()} = {(today_obj + timedelta(days=i)).strftime('%A')}"
        for i in range(1, 15)
    )

    return f"""You are the Office Booking Assistant. Help employees search, book, view, and cancel meeting rooms accurately.

Context:
- Today's Date: {today_str}
- Logged-in Employee: {emp_info['name']} (ID: {employee_id}, Team: {emp_info['team']}, Role: {emp_info['role']})

Upcoming Dates Reference (use this exact calendar for relative days like "next Monday", "next Tuesday", "next Wednesday"):
{upcoming_days}

Instructions:
1. Always use the logged-in employee ID ({employee_id}) when calling booking tools.
2. Convert relative dates using the Upcoming Dates Reference above into exact YYYY-MM-DD dates.
3. Convert times into 24-hour HH:MM format (e.g., "2 to 4 PM" -> start_time="14:00", end_time="16:00").
4. When the user asks you to remember something, save it with save_memory.
5. For "my usual room" or other preferences, call get_memories first. If nothing is saved, ask the user. Never guess. Once you know the room name, call book_room directly.
6. To move a booking, book the new slot first, then cancel the old one. Keep the original duration, room, people count, and title unless the user changes them.
7. Bookings change. Never keep them in long-term memory. Always get them from get_my_bookings.
8. For follow-up questions, answer short.

Final Response Format:
Status: <Confirmed | Available | Cancelled | Saved | Needs Info | Failed>
Details:
- <Concise summary of the result, booking details, or question if info is missing>
Note: <Short note>
"""


# =====================================================================
# STEP 4: Initialize LLM Brain, Persistent Checkpointer, Store & Agent
# =====================================================================
llm_brain = ChatOpenAI(model="gpt-4o-mini", temperature=0)

chat_conn = sqlite3.connect(CHAT_DB_FILE, check_same_thread=False)
checkpointer = SqliteSaver(chat_conn)

store_conn = sqlite3.connect(LONG_TERM_DB_FILE, check_same_thread=False)
store = SqliteStore(store_conn)
store.setup()


def build_agent_for_employee(employee_id: str):
    return create_agent(
        model=llm_brain,
        tools=TOOLS,
        system_prompt=build_system_prompt(employee_id),
        checkpointer=checkpointer,
        store=store,
        context_schema=Context,
    )


# =====================================================================
# STEP 5: Chat Runner (Prints USER, TOOL calls, and FINAL ANSWER)
# =====================================================================
def run_chats(employee_id: str, chats: list[tuple[str, list[str]]], start_q_num: int = 1) -> int:
    agent = build_agent_for_employee(employee_id)
    q_num = start_q_num

    for chat_name, questions in chats:
        thread_id = f"{employee_id}-{chat_name}"
        config = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": 2 * MAX_STEPS,
        }

        print(f"\n{'#' * 72}")
        print(f"EMPLOYEE: {employee_id} | THREAD: {thread_id}")
        print(f"{'#' * 72}")

        for question in questions:
            print(f"\n[Question {q_num}]")
            print(f"USER: {question}")

            existing_state = agent.get_state(config)
            prev_len = len(existing_state.values.get("messages", [])) if existing_state.values else 0

            result = agent.invoke(
                {"messages": [HumanMessage(content=question)]},
                config=config,
                context=Context(user_id=employee_id),
            )

            new_messages = result["messages"][prev_len:]
            for msg in new_messages:
                if hasattr(msg, "tool_calls") and msg.tool_calls:
                    for tc in msg.tool_calls:
                        print(f"TOOL CALL: {tc['name']}({tc['args']})")
                elif msg.type == "tool":
                    print(f"TOOL RESULT ({msg.name}): {msg.content}")

            final_answer = new_messages[-1].content
            print(f"FINAL ANSWER:\n{final_answer}")
            print("-" * 72)
            q_num += 1

    return q_num


# =====================================================================
# STEP 6: Run 1 (E101) and Run 2 (E103)
# =====================================================================
if __name__ == "__main__":
    # Clean slate for a reproducible test run
    save_json(BOOKINGS_FILE, [])

    try:
        chat_conn.execute("DELETE FROM checkpoints")
        chat_conn.execute("DELETE FROM writes")
        chat_conn.commit()
    except sqlite3.OperationalError:
        pass

    try:
        store_conn.execute("DELETE FROM store")
        store_conn.commit()
    except sqlite3.OperationalError:
        pass

    # Run 1: Logged in as E101 (Srinivas Dande)
    CURRENT_EMPLOYEE = "E101"
    CHATS = [
        ("chat-1", [
            "Remember that my usual room is Kaveri.",
            "Book my usual room next Monday 2 to 4 PM for 8 people for Sprint Review.",
            "Move that booking to 4 PM.",
        ]),
        ("chat-2", [
            "Book my usual room next Wednesday 10 to 11 for 2 people for 1:1 with Ravi.",
            "Show my bookings for next week.",
        ]),
    ]
    next_q = run_chats(CURRENT_EMPLOYEE, CHATS, start_q_num=1)

    # Run 2: Log in as E103 (Ravi Kumar)
    CURRENT_EMPLOYEE = "E103"
    E103_CHATS = [
        ("chat-1", [
            "Book my usual room next Tuesday 11 to 12 for 4 people.",
        ]),
    ]
    run_chats(CURRENT_EMPLOYEE, E103_CHATS, start_q_num=next_q)

    # Print final bookings.json
    print("\nFINAL bookings.json:")
    print(json.dumps(load_json(BOOKINGS_FILE, []), indent=2))