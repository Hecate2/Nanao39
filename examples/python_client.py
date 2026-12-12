#!/usr/bin/env python3
"""Minimal HTTP client for junqi-server.

Creates a game room, asks the server for layouts, starts the game, then plays a
whole game with the engine's own AI on both seats and prints the result.

    python3 examples/python_client.py
    python3 examples/python_client.py --map two --vis dark
"""

import argparse
import json
import time
import urllib.request

HOST = "http://127.0.0.1:8420"


def call(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        HOST + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="GET" if body is None else "POST",
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        out = json.loads(r.read().decode())
    if isinstance(out, dict) and out.get("error"):
        raise RuntimeError(out["error"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="two")
    ap.add_argument("--vis", default="dark")
    ap.add_argument("--seat", type=int, default=0)
    args = ap.parse_args()

    created = call("/api/rooms", {
        "map": args.map,
        "vis": args.vis,
        "seats": ["human", "open", "bot:normal", "open"],
    })
    room, key = created["room"], created["key"]
    print("room", room)

    # Ask the server for a recommended layout for our seat.
    call("/api/layout", {"room": room, "key": key, "seat": args.seat, "layout": []})
    state = call("/api/start", {"room": room, "key": key})
    print("phase", state["phase"], "turn", state.get("turn"))

    # Let the engine suggest a move for whoever is to move, and play it.
    for _ in range(400):
        state = call("/api/state?room=%s&seat=%d" % (room, args.seat))
        if state["phase"] != "playing":
            break
        seat = state["turn"]
        adv = call("/api/advice", {"room": room, "key": key, "seat": seat})
        call("/api/move", {"room": room, "key": key, "seat": seat,
                           "from": adv["from"], "to": adv["to"]})
        print("seat", seat, adv["from"], "->", adv["to"], adv["ms"], "ms")
        time.sleep(0.05)

    state = call("/api/state?room=%s&seat=%d" % (room, args.seat))
    print("result:", state["phase"], "winner", state.get("winner"), "plies", state.get("ply"))


if __name__ == "__main__":
    main()
