# -*- coding: utf-8 -*-
# Copyright (c) 2025 Ruizhe Lin
# Licensed under the MIT License.

"""
Named Trigger Box schemes: each stores every DO#1-8 and AO#1-4 row (exactly what Fire sends).
Kept in trigger_schemes.json in the user's config folder, next to gui_state.json.
"""

import json
import os
import time

from minimiao.gui import gui_state

FILE = "trigger_schemes.json"


def path():
    return os.path.join(os.path.dirname(gui_state.state_path()), FILE)


def load_all(fn=None) -> dict:
    """{name: {"outputs": [...], "saved": "..."}}; empty if there is no (readable) file."""
    fn = fn or path()
    try:
        with open(fn) as f:
            data = json.load(f)
        schemes = data.get("schemes", {})
        return {str(k): v for k, v in schemes.items() if isinstance(v, dict) and isinstance(v.get("outputs"), list)}
    except (OSError, ValueError, AttributeError):
        return {}


def save_all(schemes: dict, fn=None) -> str:
    fn = fn or path()
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    tmp = fn + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"schema": "minimiao.trigger_schemes/1", "schemes": schemes}, f, indent=1)
    os.replace(tmp, fn)
    return fn


def entry(outputs: list) -> dict:
    return {"outputs": outputs, "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
