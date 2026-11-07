"""The community run's signed switch (kansai.community): Ed25519 against RFC 8032's test vectors, announcements that
only the owner's key can make, and `kansai community` reading one from a file. Offline: nothing here touches the network."""

import io
import json
import os
import sys
import tempfile
from contextlib import redirect_stdout

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from kansai import community as cm
from kansai import cli

# RFC 8032, section 7.1, tests 1-3: secret, public, message, signature
VECTORS = [
    ("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
     "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a", "",
     "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"),
    ("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
     "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c", "72",
     "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"),
    ("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
     "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025", "af82",
     "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a"),
]


def refused(fn, has):
    try:
        fn()
    except cm.CommunityError as e:
        assert has in str(e), (has, str(e))
        return
    raise AssertionError(f"accepted, expected a refusal mentioning {has!r}")


def check_ed25519():
    for sk, pk, msg, sig in VECTORS:
        sk, pk, msg, sig = bytes.fromhex(sk), bytes.fromhex(pk), bytes.fromhex(msg), bytes.fromhex(sig)
        assert cm.public_key(sk) == pk
        assert cm.sign(sk, msg) == sig
        assert cm.verify(pk, msg, sig)
        assert not cm.verify(pk, msg + b"!", sig)
        bad = bytearray(sig)
        bad[5] ^= 1
        assert not cm.verify(pk, msg, bytes(bad))
        assert not cm.verify(pk, msg, sig[:63])            # malformed is simply False
        bad_s = sig[:32] + (int.from_bytes(sig[32:], "little") + cm._Q).to_bytes(32, "little")
        assert not cm.verify(pk, msg, bad_s)               # s >= L: refused (no malleability)
    print("Ed25519 = RFC 8032's test vectors (keys, signatures, verification); tampered and malformed signatures refused: OK")


def check_announcements(d):
    key = os.path.join(d, "owner", "community.key")
    pub = cm.keygen(key)
    assert oct(os.stat(key).st_mode & 0o777) == "0o600" and oct(os.stat(os.path.dirname(key)).st_mode & 0o777) == "0o700"
    assert cm.keygen(key) == pub                            # never overwritten
    payload = dict(run="Kansai Odysseus 1.0", status="open", summary="A test run.", issued="2026-11-06T12:00:00Z",
                   opens="2026-12-01T18:00:00Z", join=dict(how="Ask for an invite.", host="kansai.example:7651"),
                   links=[dict(title="Plan", url="https://example.org/plan")])
    refused(lambda: cm.announce(payload, key_file=key), "isn't the one KansaiML trusts")   # not the built-in key
    doc = cm.announce(payload, key_file=key, trusted=pub)
    text = json.dumps(doc)
    assert cm.read(text, trusted=pub) == payload
    refused(lambda: cm.read(text), "isn't signed by KansaiML's owner")                      # the built-in key: not ours
    t = dict(doc, payload=doc["payload"].replace("kansai.example", "evil.example"))
    refused(lambda: cm.read(json.dumps(t), trusted=pub), "isn't signed")                    # a host swapped in transit
    refused(lambda: cm.read(json.dumps(dict(doc, signature="00" * 64)), trusted=pub), "isn't signed")
    refused(lambda: cm.read(json.dumps(dict(doc, signature="zz")), trusted=pub), "isn't signed")
    refused(lambda: cm.read("{not json", trusted=pub), "isn't JSON")
    refused(lambda: cm.read(json.dumps(dict(doc, format="other")), trusted=pub), "not a KansaiML community announcement")
    refused(lambda: cm.read("x" * (cm.MAX_BYTES + 1), trusted=pub), "too large")
    old = cm.announce(dict(payload, expires="2026-11-07T00:00:00Z"), key_file=key, trusted=pub)
    assert cm.read(json.dumps(old), trusted=pub, now=cm._epoch("2026-11-06T23:59:59Z"))["status"] == "open"
    refused(lambda: cm.read(json.dumps(old), trusted=pub, now=cm._epoch("2026-11-07T00:00:01Z")), "expired")
    refused(lambda: cm.announce(dict(payload, status="maybe"), key_file=key, trusted=pub), "status is one of")
    refused(lambda: cm.announce(dict(payload, weight=0.5), key_file=key, trusted=pub), "float isn't allowed")
    refused(lambda: cm.announce(dict(payload, links=[dict(title="x", url="http://x")]), key_file=key, trusted=pub), "https://")
    refused(lambda: cm.announce(dict(payload, summary=" "), key_file=key, trusted=pub), "needs a summary")
    refused(lambda: cm.fetch("http://example.org/community.json"), "only fetched over https")
    print("announcements: only the owner's key opens the run; a swapped host, a forged or malformed signature, a wrong "
          "format, an oversized file and an expired announcement are refused: OK")
    return pub, doc


def check_status_and_cli(d, pub, doc):
    path = os.path.join(d, "community.json")
    json.dump(doc, open(path, "w"))
    st = cm.status(file=path, trusted=pub)
    assert st["verified"] and st["open"] and st["run"] == "Kansai Odysseus 1.0"
    st = cm.status(file=path)                                # the built-in key: this test's key isn't trusted
    assert not st["verified"] and not st["open"] and "isn't signed" in st["reason"]
    # the command line, with the built-in key as the trusted one
    old_key, cm.OWNER_KEY = cm.OWNER_KEY, pub
    try:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli.run(["community", "--json", "--file", path], cli.Context(cli.Home(os.path.join(d, "home"))))
        assert code == 0, buf.getvalue()
        res = json.loads(buf.getvalue().strip().splitlines()[-1])
        assert res["verified"] and res["open"] and res["join"]["host"] == "kansai.example:7651"
    finally:
        cm.OWNER_KEY = old_key
    print("`kansai community` shows the run from a genuine announcement and hides it otherwise: OK")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        check_ed25519()
        pub, doc = check_announcements(d)
        check_status_and_cli(d, pub, doc)
    print("\nCommunity switch test passed.")
