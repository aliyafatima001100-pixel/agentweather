import time

import requests

RETRY_STATUS = (429, 500, 502, 503, 504)


def get_with_retry(url, params=None, retries=5, timeout=20):
    """requests.get with retries and growing waits (1, 2, 4, 8 seconds).
    Network drops, timeouts and server errors are retried; 401/403/404 etc. are not."""
    last = None
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
        except requests.RequestException as e:
            last = e
        else:
            if r.status_code < 400:
                return r
            if r.status_code not in RETRY_STATUS:
                r.raise_for_status()
            last = requests.HTTPError(f"HTTP {r.status_code}")
        wait = 2 ** attempt
        print(f"[RETRY] attempt {attempt + 1}/{retries} failed: {str(last)[:90]} (waiting {wait}s)")
        time.sleep(wait)
    raise last