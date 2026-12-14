"""NVIDIA NIM adapter with bounded retries, rate limiting, and safe errors."""
import threading
import time
import requests
from .common import load_credentials


class NIMJudge:
    def __init__(self, config):
        key = load_credentials()
        if not key:
            raise RuntimeError('Set NVIDIA_API_KEY in .env; never put the key in source code.')
        self.headers = {'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'}
        self.url = config['base_url'].rstrip('/')
        self.max_attempts = config.get('max_attempts', 5)
        rpm = config.get('requests_per_minute', 36)
        if not 0 < rpm <= config.get('account_rate_limit_rpm', 40):
            raise ValueError('Request rate must be positive and within the account RPM limit.')
        self.interval = 60 / rpm
        self.lock = threading.Lock()
        self.next_request = 0.0
        self.stop_event = threading.Event()

    def pause(self, seconds):
        if self.stop_event.wait(max(0, seconds)):
            raise RuntimeError('Collection interrupted; completed judgments remain cached.')

    def wait_for_slot(self):
        with self.lock:
            now = time.monotonic()
            slot = max(now, self.next_request)
            self.next_request = slot + self.interval
        self.pause(slot - now)

    def models(self):
        response = requests.get(self.url + '/models', headers=self.headers, timeout=60)
        if response.status_code != 200:
            raise RuntimeError(f'NIM model listing returned HTTP {response.status_code}')
        return sorted(row['id'] for row in response.json()['data'])

    def generate(self, model, messages, temperature, max_tokens, seed, enable_thinking=False):
        payload = dict(model=model, messages=messages, temperature=temperature,
                       top_p=1.0, max_tokens=max_tokens, stream=False, seed=seed,
                       chat_template_kwargs={'enable_thinking': enable_thinking})
        errors = []
        start = time.monotonic()
        for attempt in range(1, self.max_attempts + 1):
            self.wait_for_slot()
            try:
                response = requests.post(self.url + '/chat/completions', headers=self.headers,
                                         json=payload, timeout=(20, 180))
            except requests.RequestException as exc:
                # Preserve useful network diagnostics while redacting credentials.
                secret = self.headers['Authorization'].removeprefix('Bearer ')
                detail = str(exc).replace(secret, '[REDACTED]')[:350]
                errors.append(type(exc).__name__ + ': ' + detail)
                if attempt == self.max_attempts:
                    break
                self.pause(min(2**attempt, 30))
                continue
            if response.status_code != 200:
                errors.append(f'HTTP {response.status_code}')
                if response.status_code not in (408, 429, 500, 502, 503, 504):
                    raise RuntimeError(f'NIM returned HTTP {response.status_code} for {model}; stop and check access/configuration.')
                if response.status_code == 429:
                    # A shared cooldown prevents every worker independently hammering
                    # an overloaded endpoint. Persisted results make stopping safe.
                    with self.lock:
                        self.interval = max(self.interval, 60 / 36)
                        self.next_request = max(self.next_request, time.monotonic() + 60)
                if attempt < self.max_attempts:
                    try:
                        delay = float(response.headers.get('Retry-After', 2**attempt))
                    except ValueError:
                        delay = 2**attempt
                    self.pause(min(delay, 60))
                continue
            body = response.json()
            choice = body['choices'][0]
            usage = body.get('usage') or {}
            return dict(text=choice['message'].get('content') or '',
                        finish_reason=choice.get('finish_reason'),
                        prompt_tokens=usage.get('prompt_tokens', 0),
                        completion_tokens=usage.get('completion_tokens', 0),
                        seconds=time.monotonic() - start, attempts=attempt,
                        retry_errors=errors, response_id=body.get('id'),
                        served_model=body.get('model'), system_fingerprint=body.get('system_fingerprint'))
        raise RuntimeError(f'NIM failed after {self.max_attempts} attempts ({", ".join(errors)}); rerun to resume.')
