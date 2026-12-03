from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from threading import Lock
from time import monotonic, sleep

_lock = Lock()
_last_request = 0.0


def wait_for_api(interval=6.0):
    global _last_request
    with _lock:
        pause = interval - (monotonic() - _last_request)
        if pause > 0:
            sleep(pause)
        _last_request = monotonic()


def retry_delay(response):
    value = response.headers.get("Retry-After", "")
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            return max(0.0, (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError):
            return 0.0
