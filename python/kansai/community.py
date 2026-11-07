"""The community run's signed switch: Kansai Odysseus 1.0 appears when its owner says so, and only then.

The owner holds an Ed25519 key that never leaves their machine (`kansai community keygen` makes it in
~/.kansai/owner/community.key). Its public half is OWNER_KEY below, built into every copy of KansaiML. To open the run,
the owner runs `kansai community announce`, which writes an announcement (what the run is, how to join, when it opens)
signed with that key, and publishes the file on the website (docs/community.json, served by GitHub Pages).

The website, `kansai community` and the app show the run only when the announcement's signature checks against
OWNER_KEY. A copy of the website, a hijacked address or anything in between can't open a run of its own and lure
volunteers to its host: without the owner's key, its announcement is refused.

Nothing is fetched in the background. `kansai community` (and the app's "Check" button, which runs it) makes one HTTPS
GET of the announcement when someone asks, carrying nothing about the machine beyond what any web request does.

Format: {"format": "kansai-community/1", "key": <public key, hex>, "payload": <a JSON text>, "signature": <hex>}. The
signature covers the payload's UTF-8 bytes exactly as written, so nothing has to be re-serialized to check it, and the
payload is only parsed once it has checked. Payload fields: run, status (open, paused, closed or finished), summary,
issued, and optionally opens, expires, join {how, host, fingerprint}, links [{title, url}].

Ed25519 here is RFC 8032's reference algorithm (section 6) in plain Python, checked against the RFC's test vectors in
tests/test_community.py: the standard library has no Ed25519, and a verifier must not need anything installed.
"""

import calendar
import hashlib
import json
import os
import time
import urllib.error
import urllib.request

# The owner's public key: only announcements signed by its private half are shown. Set by `kansai community keygen`
# on the owner's machine; changing it is a release-level decision (every older copy keeps trusting the old key).
OWNER_KEY = "e5ae9db19f6bf5da059939d36eaf6dd568bc401081556be8513fca7b87cd498b"
COMMUNITY_URL = "https://v-b0.github.io/KansaiML/community.json"
FORMAT = "kansai-community/1"
STATUSES = ("open", "paused", "closed", "finished")
MAX_BYTES = 64 * 1024


class CommunityError(Exception):
    pass


# --- Ed25519 (RFC 8032, section 6) ----------------------------------------------------------------------------------

_P = 2 ** 255 - 19
_Q = 2 ** 252 + 27742317777372353535851937790883648493


def _inv(x):
    return pow(x, _P - 2, _P)


_D = -121665 * _inv(121666) % _P
_SQRT_M1 = pow(2, (_P - 1) // 4, _P)


def _add(P, Q):
    A, B = (P[1] - P[0]) * (Q[1] - Q[0]) % _P, (P[1] + P[0]) * (Q[1] + Q[0]) % _P
    C, D = 2 * P[3] * Q[3] * _D % _P, 2 * P[2] * Q[2] % _P
    E, F, G, H = B - A, D - C, D + C, B + A
    return (E * F % _P, G * H % _P, F * G % _P, E * H % _P)


def _mul(s, P):
    Q = (0, 1, 1, 0)
    while s > 0:
        if s & 1:
            Q = _add(Q, P)
        P = _add(P, P)
        s >>= 1
    return Q


def _equal(P, Q):
    return (P[0] * Q[2] - Q[0] * P[2]) % _P == 0 and (P[1] * Q[2] - Q[1] * P[2]) % _P == 0


def _recover_x(y, sign):
    if y >= _P:
        return None
    x2 = (y * y - 1) * _inv(_D * y * y + 1)
    if x2 == 0:
        return None if sign else 0
    x = pow(x2, (_P + 3) // 8, _P)
    if (x * x - x2) % _P != 0:
        x = x * _SQRT_M1 % _P
    if (x * x - x2) % _P != 0:
        return None
    if (x & 1) != sign:
        x = _P - x
    return x


_GY = 4 * _inv(5) % _P
_GX = _recover_x(_GY, 0)
_G = (_GX, _GY, 1, _GX * _GY % _P)


def _compress(P):
    z = _inv(P[2])
    x, y = P[0] * z % _P, P[1] * z % _P
    return int.to_bytes(y | ((x & 1) << 255), 32, "little")


def _decompress(s):
    if len(s) != 32:
        return None
    y = int.from_bytes(s, "little")
    sign = y >> 255
    y &= (1 << 255) - 1
    x = _recover_x(y, sign)
    return None if x is None else (x, y, 1, x * y % _P)


def _expand(seed):
    if len(seed) != 32:
        raise CommunityError("an Ed25519 secret key is 32 bytes")
    h = hashlib.sha512(seed).digest()
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    return a, h[32:]


def _hq(b):
    return int.from_bytes(hashlib.sha512(b).digest(), "little") % _Q


def public_key(seed: bytes) -> bytes:
    """The 32-byte public key of a 32-byte secret seed."""
    a, _ = _expand(seed)
    return _compress(_mul(a, _G))


def sign(seed: bytes, msg: bytes) -> bytes:
    """A 64-byte Ed25519 signature of msg."""
    a, prefix = _expand(seed)
    A = _compress(_mul(a, _G))
    r = _hq(prefix + msg)
    R = _compress(_mul(r, _G))
    s = (r + _hq(R + A + msg) * a) % _Q
    return R + int.to_bytes(s, 32, "little")


def verify(public: bytes, msg: bytes, signature: bytes) -> bool:
    """Whether signature is public's Ed25519 signature of msg (malformed input is simply False)."""
    if len(public) != 32 or len(signature) != 64:
        return False
    A, R = _decompress(public), _decompress(signature[:32])
    if A is None or R is None:
        return False
    s = int.from_bytes(signature[32:], "little")
    if s >= _Q:
        return False
    return _equal(_mul(s, _G), _add(R, _mul(_hq(signature[:32] + public + msg), A)))


# --- the owner's key ------------------------------------------------------------------------------------------------

def home():
    return os.environ.get("KANSAI_HOME") or os.path.expanduser("~/.kansai")


def key_path():
    return os.path.join(home(), "owner", "community.key")


def keygen(path=None):
    """The owner's key: made once (0600, in a 0700 folder), never overwritten. Returns its public key, hex."""
    path = path or key_path()
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(os.urandom(32).hex() + "\n")
    return public_key(_read_seed(path)).hex()


def _read_seed(path):
    try:
        seed = bytes.fromhex(open(path).read().strip())
    except (OSError, ValueError):
        raise CommunityError(f"no owner key at {path}: make one with `kansai community keygen`")
    if len(seed) != 32:
        raise CommunityError(f"{path} isn't an Ed25519 key")
    return seed


# --- announcements --------------------------------------------------------------------------------------------------

def _plain(x, where="payload"):
    """Only what JSON carries the same way in every language: text, whole numbers, true/false, null, lists, objects."""
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return
    if isinstance(x, int):
        if abs(x) > 2 ** 53:
            raise CommunityError(f"{where}: a number too large for JavaScript")
        return
    if isinstance(x, list):
        for i, v in enumerate(x):
            _plain(v, f"{where}[{i}]")
        return
    if isinstance(x, dict):
        for k, v in x.items():
            if not isinstance(k, str):
                raise CommunityError(f"{where}: keys must be text")
            _plain(v, f"{where}.{k}")
        return
    raise CommunityError(f"{where}: {type(x).__name__} isn't allowed (text, whole numbers, true/false, lists, objects)")


def check_payload(p):
    """The fields an announcement must have, and only sensible values in them."""
    if not isinstance(p, dict):
        raise CommunityError("an announcement's payload is an object")
    _plain(p)
    for k in ("run", "status", "summary", "issued"):
        if not isinstance(p.get(k), str) or not p[k].strip():
            raise CommunityError(f"the announcement needs a {k}")
    if p["status"] not in STATUSES:
        raise CommunityError(f"status is one of {', '.join(STATUSES)}")
    for k in ("opens", "expires"):
        if k in p and not isinstance(p[k], str):
            raise CommunityError(f"{k} is a date and time, e.g. 2026-12-01T18:00:00Z")
    links = p.get("links", [])
    if not isinstance(links, list) or any(not isinstance(l, dict) or not str(l.get("url", "")).startswith("https://") for l in links):
        raise CommunityError("links are objects with a title and an https:// url")
    join = p.get("join", {})
    if not isinstance(join, dict):
        raise CommunityError("join is an object (how, host, fingerprint)")
    return p


def announce(payload, key_file=None, trusted=None):
    """The signed announcement (a dict ready for json.dump) of payload, with the owner's key. The key must be the one
    this copy of KansaiML trusts, so an announcement nobody's app would show is never published by mistake."""
    seed = _read_seed(key_file or key_path())
    pub = public_key(seed).hex()
    if pub != (trusted or OWNER_KEY):
        raise CommunityError("this key isn't the one KansaiML trusts (community.OWNER_KEY): an announcement signed with it "
                             "would be refused everywhere")
    text = json.dumps(check_payload(dict(payload)), ensure_ascii=False, indent=1, sort_keys=True)
    return dict(format=FORMAT, key=pub, payload=text, signature=sign(seed, text.encode("utf-8")).hex())


def read(doc, trusted=None, now=None):
    """The payload of a signed announcement (a dict, or JSON text), if its signature checks against the trusted key and
    it hasn't expired. Raises CommunityError with the reason otherwise."""
    if isinstance(doc, (bytes, str)):
        if len(doc) > MAX_BYTES:
            raise CommunityError("the announcement is too large")
        try:
            doc = json.loads(doc)
        except ValueError:
            raise CommunityError("the announcement isn't JSON")
    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        raise CommunityError("not a KansaiML community announcement")
    key = trusted or OWNER_KEY
    try:
        ok = verify(bytes.fromhex(key), str(doc.get("payload", "")).encode("utf-8"), bytes.fromhex(str(doc.get("signature", ""))))
    except ValueError:
        ok = False
    if not ok:
        raise CommunityError("the announcement isn't signed by KansaiML's owner: ignored")
    try:
        p = check_payload(json.loads(doc["payload"]))
    except ValueError:
        raise CommunityError("the signed payload isn't JSON")
    exp = p.get("expires")
    if exp and _epoch(exp) < (now if now is not None else time.time()):
        raise CommunityError(f"the announcement expired at {exp}")
    return p


def _epoch(iso):
    """seconds since 1970 of a UTC time written 2026-12-01T18:00:00Z"""
    try:
        return calendar.timegm(time.strptime(iso, "%Y-%m-%dT%H:%M:%SZ"))
    except ValueError:
        raise CommunityError(f"{iso} isn't a UTC date and time like 2026-12-01T18:00:00Z")


def fetch(url=None, timeout=10.0):
    """One HTTPS GET of the announcement: its text, or None when there is none (404: not announced yet)."""
    url = url or COMMUNITY_URL
    if not url.startswith("https://"):
        raise CommunityError("the announcement is only fetched over https")
    req = urllib.request.Request(url, headers={"User-Agent": "kansai-community"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read(MAX_BYTES + 1).decode("utf-8")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise CommunityError(f"the website answered {e.code}")
    except (urllib.error.URLError, OSError) as e:
        raise CommunityError(f"couldn't reach the website ({getattr(e, 'reason', e)})")


def status(url=None, file=None, trusted=None):
    """What `kansai community` reports: {open, announced, verified, run?, status?, ..., reason?}."""
    text = open(file).read() if file else fetch(url)
    if text is None:
        return dict(announced=False, verified=False, open=False, reason="Kansai Odysseus 1.0 hasn't been announced yet")
    try:
        p = read(text, trusted=trusted)
    except CommunityError as e:
        return dict(announced=True, verified=False, open=False, reason=str(e))
    return dict(p, announced=True, verified=True, open=p["status"] == "open")
