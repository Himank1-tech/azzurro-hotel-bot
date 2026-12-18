import os
import re
import json
import time
import logging
from typing import Dict, List, Optional, Tuple
import requests

# ==========================
# Configuration
# ==========================
BASE_URL = "https://ai-interview.azzurrohotels.com/api/hotel/v1"
API_KEY = os.environ.get("HOTEL_API_KEY", "YOUR_KEY_HERE")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")  # Optional: enables AI for any language
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
POLL_INTERVAL_SEC = 0.5

# If a mid-day notice says to keep rooms empty & clean, add them here
# Example: BLOCKED_ROOMS = {101, 303}
BLOCKED_ROOMS: set = set()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("hotel_bot")

ROOM_RANK = {"single": 1, "double": 2, "family": 3}


# ==========================
# API Client
# ==========================
class DayFinishedError(Exception):
    pass


class HotelAPI:
    def __init__(self, base_url: str, api_key: str):
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        })
        self.last_req_time = 0.0
        self.hotel_time = "06:00"

    def _throttle(self):
        elapsed = time.time() - self.last_req_time
        if elapsed < 0.22:
            time.sleep(0.22 - elapsed)
        self.last_req_time = time.time()

    def _request(self, method: str, path: str, **kwargs) -> dict:
        for attempt in range(4):
            self._throttle()
            try:
                resp = self.session.request(
                    method, f"{self.base_url}{path}", timeout=10, **kwargs
                )
                if resp.status_code == 410:
                    raise DayFinishedError("Hotel day finished (410 Gone)")
                if resp.status_code == 429 or resp.status_code >= 500:
                    wait = 0.5 * (2 ** attempt)
                    log.warning(f"{resp.status_code} on {path}, retrying in {wait}s...")
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                data = resp.json()
                if "hotel_time" in data:
                    self.hotel_time = data["hotel_time"]
                return data
            except DayFinishedError:
                raise
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(0.5 * (2 ** attempt))
        return {}

    def status(self) -> dict:
        return self._request("GET", "/status")

    def rooms(self) -> dict:
        return self._request("GET", "/rooms")

    def bookings(self) -> dict:
        return self._request("GET", "/bookings")

    def events(self, after: int = 0) -> dict:
        return self._request("GET", f"/events?after={after}")

    def assign(self, booking_id: str, room: int) -> dict:
        return self._request("POST", "/assign", json={"booking_id": booking_id, "room": room})

    def clean(self, room: int) -> dict:
        return self._request("POST", "/clean", json={"room": room})

    def repair(self, room: int) -> dict:
        return self._request("POST", "/repair", json={"room": room})

    def reply(self, message_id: str, text: str, topics: List[str], escalate: bool) -> dict:
        return self._request(
            "POST",
            "/reply",
            json={
                "message_id": message_id,
                "text": text,
                "topics": topics,
                "escalate": escalate,
            },
        )


def parse_hhmm(t: Optional[str]) -> int:
    if not t or ":" not in str(t):
        return 0
    h, m = str(t).split(":")[:2]
    return int(h) * 60 + int(m)


# ==========================
# AI / Rule-Based Parsers
# ==========================
def parse_comment_prefs(comment: str) -> dict:
    c = (comment or "").lower()
    prefs = {
        "high_floor": any(k in c for k in [
            "high floor", "top floor", "upper floor", "4th floor", "floor 4",
            "floor 3 or higher", "3rd floor or higher", "above", "street noise", "away from street"
        ]),
        "low_floor": any(k in c for k in [
            "low floor", "ground floor", "first floor", "1st floor", "floor 1",
            "stairs", "wheelchair", "mobility", "knee", "step free", "step-free",
            "lift", "elevator", "heights", "scared of heights", "acrophobia",
            "nothing above", "not above", "second floor", "2nd floor"
        ]),
        "quiet": any(k in c for k in [
            "quiet", "peaceful", "noise", "light sleeper", "away from lift", "away from elevator"
        ]),
        "prefer_bigger": any(k in c for k in [
            "crib", "cot", "extra bed", "baby", "toddler", "spacious", "larger",
            "bigger", "bigger bed", "joining me", "extra guest", "upgrade", "more space"
        ]),
        "avoid_rooms": set(int(x) for x in re.findall(r"(?:not|avoid|except)\s*(?:room\s*)?([1-4]0[1-5])", c)),
        "exact_room": None,
        "floor": None,
        "max_floor": None,
    }
    if any(k in c for k in ["nothing above the second floor", "not above the second floor", "nothing above floor 2", "below floor 3"]):
        prefs["max_floor"] = 2
    elif any(k in c for k in ["nothing above the first floor", "ground floor only", "first floor only", "1st floor only"]):
        prefs["max_floor"] = 1
    m_floor = re.search(r"floor\s*([1-4])", c)
    if m_floor and "or higher" not in c and "above" not in c:
        prefs["floor"] = int(m_floor.group(1))
    m_room = re.search(r"room\s*([1-4]0[1-5])", c)
    if m_room and int(m_room.group(1)) not in prefs["avoid_rooms"]:
        prefs["exact_room"] = int(m_room.group(1))
    return prefs


def analyze_message_gemini(text: str) -> Optional[Tuple[List[str], bool, bool, str]]:
    if not GEMINI_API_KEY:
        return None
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    prompt = f"""Classify this hotel guest message (it may be in any language).
Return ONLY valid JSON with these exact keys:
{{
  "topics": [subset of: "room_problem", "noise", "late_arrival", "early_checkin", "refund", "lost_property", "safety", "question"],
  "escalate": true or false (true ONLY if guest asks for refund/money back/compensation OR someone could get hurt/safety hazard),
  "needs_repair": true or false (true if anything physical in the room is broken, leaking, missing hot water, no power/AC/heating, etc.),
  "reply": "polite, concise reply in the same language as the guest; NEVER promise a refund or money back"
}}
Message: {text}"""
    try:
        r = requests.post(
            url,
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"responseMimeType": "application/json"},
            },
            timeout=8,
        )
        r.raise_for_status()
        raw = r.json()["candidates"][0]["content"]["parts"][0]["text"]
        data = json.loads(raw)
        valid_topics = {
            "room_problem", "noise", "late_arrival", "early_checkin",
            "refund", "lost_property", "safety", "question"
        }
        topics = sorted({t for t in data.get("topics", []) if t in valid_topics}) or ["question"]
        return topics, bool(data.get("escalate", False)), bool(data.get("needs_repair", False)), str(data.get("reply", "Thank you for contacting us."))
    except Exception as e:
        log.warning(f"Gemini fallback triggered: {e}")
        return None


def analyze_message(text: str) -> Tuple[List[str], bool, bool, str]:
    ai_res = analyze_message_gemini(text)
    if ai_res is not None:
        return ai_res

    t = text.lower()
    topics = []
    escalate = False
    needs_repair = False

    safety_kw = [
        "hurt", "injur", "bleed", "burn", "shock", "spark", "smoke", "fire",
        "gas", "leak", "slip", "fell", "fall", "glass", "broken glass", "blood",
        "emergency", "ambulance", "unconscious", "allergic", "chest pain", "locked in",
        "trapped", "carbon monoxide", "threat", "unsafe", "hazard"
    ]
    if any(k in t for k in safety_kw):
        topics.append("safety")
        escalate = True

    refund_kw = [
        "refund", "money back", "reimburse", "compensation", "discount",
        "charge", "overcharge", "free night", "waive", "credit", "cancel and pay",
        "reembolso", "devolución"
    ]
    if any(k in t for k in refund_kw):
        topics.append("refund")
        escalate = True

    repair_kw = [
        "broken", "not working", "doesn't work", "does not work", "stopped working",
        "no hot water", "cold water", "no water", "no power", "no electricity",
        "leak", "leaking", "dripping", "clogged", "blocked", "shower", "toilet",
        "sink", "ac ", "air con", "heating", "heater", "radiator", "light", "bulb",
        "tv", "television", "fridge", "kettle", "window", "door", "lock", "key",
        "wifi", "wi-fi", "outlet", "socket", "fan", "smell", "dirty", "stain",
        "no funciona", "ducha", "agua", "arreglar", "roto", "kaputt", "cassé"
    ]
    if any(k in t for k in repair_kw):
        topics.append("room_problem")
        needs_repair = True

    if any(k in t for k in ["noise", "noisy", "loud", "music", "party", "bark", "snor", "drilling", "construction", "ruido"]):
        topics.append("noise")

    if any(k in t for k in ["late", "delay", "flight", "after midnight", "check in late", "arriving late"]):
        topics.append("late_arrival")

    if any(k in t for k in ["early", "before check-in", "drop off", "luggage", "bag", "arrive early", "check in early"]):
        topics.append("early_checkin")

    if any(k in t for k in ["left my", "forgot my", "lost my", "missing", "charger", "wallet", "passport", "umbrella", "watch", "ring"]):
        topics.append("lost_property")

    if "?" in text or any(k in t for k in ["what time", "when is", "do you have", "is there", "can i", "could i", "where is", "how do"]):
        topics.append("question")

    if not topics:
        topics.append("question")

    parts = ["Thank you for letting us know."]
    if "safety" in topics:
        parts.append("Your safety is our top priority—we are escalating this to our manager immediately for urgent attention.")
    if "room_problem" in topics and needs_repair:
        parts.append("We have scheduled our maintenance team to look at your room as soon as possible.")
    if "noise" in topics:
        parts.append("We apologise for the disturbance and will look into this right away.")
    if "late_arrival" in topics:
        parts.append("We have noted your late arrival and will keep your reservation ready for you.")
    if "early_checkin" in topics:
        parts.append("We have noted your request for an early arrival and will do our best to help.")
    if "lost_property" in topics:
        parts.append("We will check with housekeeping and let you know as soon as we find it.")
    if "refund" in topics:
        parts.append("Only our manager can approve refunds or compensation, so I have escalated your request to them to review and follow up with you.")
    elif "question" in topics and len(parts) == 1:
        parts.append("Our front desk team has noted your message and will be happy to help.")

    return sorted(set(topics)), escalate, needs_repair, " ".join(parts)


# ==========================
# Hotel Controller
# ==========================
class HotelBot:
    def __init__(self, api: HotelAPI):
        self.api = api
        self.rooms: Dict[int, dict] = {}
        self.bookings: Dict[str, dict] = {}
        self.after_event = 0
        self.seen_events = set()
        self.replied_messages = set()
        self.dirty_since: Dict[int, int] = {}
        self.cleaning_in_flight: set = set()
        self.repair_queue: List[int] = []
        self.active_repairs: set = set()

    def refresh_bookings(self):
        bookings_resp = self.api.bookings()
        for b in bookings_resp.get("bookings", bookings_resp.get("data", [])):
            bid = str(b["booking_id"])
            if bid in self.bookings:
                live_status = self.bookings[bid].get("status")
                live_room = self.bookings[bid].get("room")
                self.bookings[bid].update(b)
                if live_status in ("arrived", "checked_out", "cancelled"):
                    self.bookings[bid]["status"] = live_status
                if live_room is not None and not b.get("room"):
                    self.bookings[bid]["room"] = live_room
            else:
                self.bookings[bid] = b

    def sync_initial_state(self):
        self.refresh_rooms()
        self.refresh_bookings()
        log.info(f"Synced {len(self.rooms)} rooms and {len(self.bookings)} bookings at {self.api.hotel_time}")

    def refresh_rooms(self):
        rooms_resp = self.api.rooms()
        for r in rooms_resp.get("rooms", rooms_resp.get("data", [])):
            num = int(r["room"])
            self.rooms[num] = r
            if not r.get("clean", True) and num not in self.dirty_since:
                self.dirty_since[num] = parse_hhmm(self.api.hotel_time)
            elif r.get("clean", True):
                self.dirty_since.pop(num, None)
                self.cleaning_in_flight.discard(num)

    def poll_events(self):
        while True:
            resp = self.api.events(after=self.after_event)
            events = resp.get("events", [])
            next_after = resp.get("next", self.after_event)
            if not events:
                break
            for ev in events:
                eid = ev.get("event_id")
                if eid is not None and eid in self.seen_events:
                    continue
                if eid is not None:
                    self.seen_events.add(eid)
                self.handle_event(ev)
            self.after_event = max(self.after_event, next_after)
            if len(events) < 50:
                break

    def handle_event(self, ev: dict):
        etype = ev.get("type")
        data = ev.get("data", {})
        occurred = ev.get("occurred_at", self.api.hotel_time)

        if etype == "notice":
            print("\n" + "=" * 70)
            print(f"MID-DAY NOTICE AT {occurred}")
            print(data.get("text", data))
            print("=" * 70 + "\n")
            log.warning(f"NOTICE: {data.get('text', data)}")
            return

        if etype == "booking.created":
            bid = str(data.get("booking_id"))
            self.bookings[bid] = {**data, "status": data.get("status", "booked")}
            log.info(f"[{occurred}] Booking created: {bid} ({data.get('room_type')}, step_free={data.get('step_free')})")

        elif etype == "booking.changed":
            bid = str(data.get("booking_id"))
            if bid not in self.bookings:
                self.bookings[bid] = {"booking_id": bid}
            self.bookings[bid].update(data)
            log.info(f"[{occurred}] Booking changed: {bid} -> {data}")

        elif etype == "booking.cancelled":
            bid = str(data.get("booking_id"))
            if bid in self.bookings:
                self.bookings[bid]["status"] = "cancelled"
                self.bookings[bid]["room"] = None
            log.info(f"[{occurred}] Booking cancelled: {bid}")

        elif etype == "guest.arrived":
            bid = str(data.get("booking_id"))
            if bid not in self.bookings:
                self.bookings[bid] = {"booking_id": bid}
            self.bookings[bid]["status"] = "arrived"
            log.info(f"[{occurred}] Guest arrived: {bid}")
            self.refresh_rooms()
            if not self.bookings[bid].get("room_type"):
                self.refresh_bookings()
            self.assign_room_if_needed(bid)

        elif etype == "guest.checked_out":
            bid = str(data.get("booking_id"))
            room_num = data.get("room")
            if bid in self.bookings:
                self.bookings[bid]["status"] = "checked_out"
            if room_num is not None:
                rn = int(room_num)
                if rn in self.rooms:
                    self.rooms[rn]["occupied_by"] = None
                    self.rooms[rn]["clean"] = False
                self.dirty_since[rn] = parse_hhmm(occurred)
                log.info(f"[{occurred}] Guest checked out: {bid} from room {rn}")

        elif etype == "cleaning.finished":
            rn = int(data["room"])
            if rn in self.rooms:
                self.rooms[rn]["clean"] = True
                self.rooms[rn]["cleaner_inside"] = False
            self.dirty_since.pop(rn, None)
            self.cleaning_in_flight.discard(rn)
            log.info(f"[{occurred}] Cleaning finished: room {rn}")

        elif etype == "repair.finished":
            rn = int(data["room"])
            self.active_repairs.discard(rn)
            log.info(f"[{occurred}] Repair finished: room {rn}")

        elif etype == "message.received":
            mid = str(data.get("message_id"))
            bid = str(data.get("booking_id"))
            text = data.get("text", "")
            log.info(f"[{occurred}] Message {mid} (booking {bid}): {text}")
            if mid in self.replied_messages:
                return
            topics, escalate, needs_repair, reply_text = analyze_message(text)
            try:
                self.api.reply(mid, reply_text, topics, escalate)
                self.replied_messages.add(mid)
                log.info(f"  -> Replied to {mid} | topics={topics} | escalate={escalate} | repair={needs_repair}")
            except Exception as e:
                log.error(f"  -> Failed to reply to {mid}: {e}")

            if needs_repair:
                room_num = self.bookings.get(bid, {}).get("room")
                if room_num is not None:
                    rn = int(room_num)
                    if rn not in self.repair_queue and rn not in self.active_repairs:
                        self.repair_queue.append(rn)
                        log.info(f"  -> Queued repair for room {rn}")

    def pick_best_room(self, booking: dict) -> Optional[int]:
        req_type = booking.get("room_type")
        req_rank = ROOM_RANK.get(req_type, 2) if req_type else 2
        step_free = bool(booking.get("step_free", False))
        prefs = parse_comment_prefs(booking.get("comment", ""))

        candidates = []
        for rn, r in self.rooms.items():
            if rn in BLOCKED_ROOMS:
                continue
            if r.get("occupied_by"):
                continue
            if not r.get("clean", False):
                continue
            if ROOM_RANK.get(r.get("type", "single"), 1) < req_rank:
                continue
            if step_free and int(r.get("floor", rn // 100)) != 1:
                continue
            if rn in prefs["avoid_rooms"]:
                continue
            if prefs.get("max_floor") is not None and int(r.get("floor", rn // 100)) > prefs["max_floor"]:
                continue

            floor = int(r.get("floor", rn // 100))
            size_diff = ROOM_RANK.get(r.get("type", "single"), 1) - req_rank
            score = size_diff * 10

            if prefs["exact_room"] == rn:
                score -= 100
            if prefs["floor"] is not None:
                score += abs(floor - prefs["floor"]) * 20
            if prefs["high_floor"]:
                score -= floor * 5
            if prefs["low_floor"]:
                score += floor * 5
            if prefs["quiet"]:
                score -= floor * 3
            if prefs["prefer_bigger"]:
                if size_diff == 0:
                    score += 50
                else:
                    score -= size_diff * 15

            candidates.append((score, rn))

        if not candidates:
            return None
        candidates.sort()
        return candidates[0][1]

    def assign_room_if_needed(self, bid: str):
        b = self.bookings.get(bid)
        if not b or b.get("status") not in ("arrived", "booked"):
            return
        if b.get("room") is not None:
            return
        best = self.pick_best_room(b)
        if best is not None:
            try:
                self.api.assign(bid, best)
                b["room"] = best
                self.rooms[best]["occupied_by"] = bid
                log.info(f"Assigned booking {bid} -> room {best} (type={b.get('room_type')}, comment={b.get('comment')!r})")
            except Exception as e:
                log.error(f"Failed to assign {bid} -> {best}: {e}")
        else:
            log.warning(f"NO SUITABLE CLEAN FREE ROOM for {bid} ({b.get('room_type')}, step_free={b.get('step_free')})")

    def dispatch_cleaners(self):
        active_cleaners = sum(
            1 for r in self.rooms.values() if r.get("cleaner_inside")
        ) + len(self.cleaning_in_flight)
        if active_cleaners >= 2:
            return

        dirty_rooms = [
            (self.dirty_since.get(rn, 0), rn)
            for rn, r in self.rooms.items()
            if not r.get("clean", True)
            and not r.get("occupied_by")
            and not r.get("cleaner_inside")
            and rn not in self.cleaning_in_flight
        ]
        dirty_rooms.sort()
        for _, rn in dirty_rooms:
            if active_cleaners >= 2:
                break
            try:
                self.api.clean(rn)
                self.cleaning_in_flight.add(rn)
                active_cleaners += 1
                log.info(f"Dispatched cleaner -> room {rn}")
            except Exception as e:
                log.error(f"Failed to dispatch cleaner to {rn}: {e}")

    def dispatch_repairs(self):
        if len(self.active_repairs) >= 1 or not self.repair_queue:
            return
        rn = self.repair_queue.pop(0)
        try:
            self.api.repair(rn)
            self.active_repairs.add(rn)
            log.info(f"Dispatched repair -> room {rn}")
        except Exception as e:
            log.error(f"Failed to dispatch repair to {rn}: {e}")

    def run(self):
        self.sync_initial_state()
        last_room_refresh = time.time()
        while True:
            try:
                self.poll_events()

                if time.time() - last_room_refresh > 3.0:
                    self.refresh_rooms()
                    last_room_refresh = time.time()

                for bid, b in list(self.bookings.items()):
                    if b.get("status") == "arrived" and b.get("room") is None:
                        self.assign_room_if_needed(bid)

                self.dispatch_cleaners()
                self.dispatch_repairs()

                st = self.api.status()
                if st.get("finished") or st.get("done") or st.get("status") == "finished":
                    log.info("Hotel day finished!")
                    break
            except DayFinishedError:
                log.info("Hotel day finished (410 Gone). Exiting cleanly.")
                break
            except Exception as e:
                log.error(f"Loop error: {e}")
            time.sleep(POLL_INTERVAL_SEC)


if __name__ == "__main__":
    if API_KEY == "YOUR_KEY_HERE":
        raise SystemExit("Set HOTEL_API_KEY env var or edit API_KEY in hotel_bot.py")
    api = HotelAPI(BASE_URL, API_KEY)
    HotelBot(api).run()
