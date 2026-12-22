# -*- coding: utf-8 -*-
"""
TriggerBox test: can a slow PWM train (5 Hz) run on a fast system clock (20 kHz)?

Spec v2.0 sec. 9.6 says all timers share one GCLK4 prescaler, which would make this fail (ERR 3).
If ARM accepts it, every timer has its own prescaler and slow trains need not cap the clock.

Close minimiao first (the serial port must be free), then from the repository folder run:
    python scripts/test_triggerbox_prescaler.py            (COM7)
    python scripts/test_triggerbox_prescaler.py COM5       (other port)

If ARM succeeds the sequence is run once: check on a scope
    OUT1: 5 pulses of 10 ms, 200 ms apart
    OUT2: 1000 pulses of 0.1 ms, 1 ms apart
"""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from minimiao.devices.trigger_box import TriggerBox  # noqa: E402


def send_all(tb, cmds):
    """Send each command, print the reply; returns the last reply, or None if a command failed."""
    reply = None
    for c in cmds:
        try:
            reply = tb.send(c, timeout=2.0)
            print(f"  {c:32s} -> {reply.strip()}")
        except Exception as e:
            print(f"  {c:32s} -> FAILED: {e}")
            return None
    return reply


def main():
    port = sys.argv[1] if len(sys.argv) > 1 else "COM7"
    print(f"TriggerBox on {port}")
    tb = TriggerBox(port)
    try:
        print("\nTest A: 5 Hz train (10 ms) + 1 kHz train (0.1 ms) on a 20 kHz clock")
        arm = send_all(tb, ["RESET", "SYSCLK:16:20000", "TRIG:8:0",
                            "DIG1:16:0;1000;5;10000;1", "DIG1EN:8:1",
                            "DIG2:16:0;1000;1000;100;2", "DIG2EN:8:1",
                            "ARM"])
        if arm is None:
            print("\nRESULT A: ARM refused -> the timers share one prescaler (as spec 9.6 says).")
        else:
            print("\nRESULT A: ARM accepted. Check the reply above: System Clock 20000 Hz and DIG1 about 5 Hz,"
                  "\n          10 ms pulse -> each timer has its own prescaler.")
            print("\nRunning the sequence once (1 s); check OUT1 / OUT2 on a scope.")
            send_all(tb, ["RUN"])
            time.sleep(1.5)
            send_all(tb, ["STATUS", "DIGSTAT1", "DIGSTAT2"])

        print("\nControl test: 5 Hz train on a 3 kHz clock (should always be accepted)")
        ok = send_all(tb, ["RESET", "SYSCLK:16:3000", "TRIG:8:0",
                           "DIG1:16:0;1000;5;10000;1", "DIG1EN:8:1", "ARM"])
        print("\nRESULT control:", "accepted" if ok is not None else "REFUSED (unexpected: check the box / port)")
        send_all(tb, ["RESET"])
    finally:
        tb.close()
    print("\nCopy everything above and send it back.")


if __name__ == "__main__":
    main()


'''
Test A: 5 Hz train (10 ms) + 1 kHz train (0.1 ms) on a 20 kHz clock
INFO: >> RESET
   OK: System reset - all channels cleared, defaults restored
  RESET                            -> OK: System reset - all channels cleared, defaults restored
INFO: >> SYSCLK:16:20000
   OK: System clock set to 20000 Hz
  SYSCLK:16:20000                  -> OK: System clock set to 20000 Hz
INFO: >> TRIG:8:0
   OK: Trigger mode = SOFTWARE (RUN)
  TRIG:8:0                         -> OK: Trigger mode = SOFTWARE (RUN)
INFO: >> DIG1:16:0;1000;5;10000;1
   OK: DIG1 pulse: start=0 ms stop=1000 ms freq=5 Hz width=10000 us out=1
  DIG1:16:0;1000;5;10000;1         -> OK: DIG1 pulse: start=0 ms stop=1000 ms freq=5 Hz width=10000 us out=1
INFO: >> DIG1EN:8:1
   OK: DIG1 enabled
  DIG1EN:8:1                       -> OK: DIG1 enabled
INFO: >> DIG2:16:0;1000;1000;100;2
   OK: DIG2 pulse: start=0 ms stop=1000 ms freq=1000 Hz width=100 us out=2
  DIG2:16:0;1000;1000;100;2        -> OK: DIG2 pulse: start=0 ms stop=1000 ms freq=1000 Hz width=100 us out=2
INFO: >> DIG2EN:8:1
   OK: DIG2 enabled
  DIG2EN:8:1                       -> OK: DIG2 enabled
INFO: >> ARM
   OK: ARMED - GCLK4 prescaler=1 (48000000 Hz)
   System Clock: 20000 Hz (TCC0, DIV1)
   DIG1: 0.0-1000.0 ms, 5.00 Hz, 10.000 ms pulse, out=1 (SW)
   DIG2: 0.0-1000.0 ms, 1000.00 Hz, 0.100 ms pulse, out=2 (SW)
  ARM                              -> OK: ARMED - GCLK4 prescaler=1 (48000000 Hz)
System Clock: 20000 Hz (TCC0, DIV1)
DIG1: 0.0-1000.0 ms, 5.00 Hz, 10.000 ms pulse, out=1 (SW)
DIG2: 0.0-1000.0 ms, 1000.00 Hz, 0.100 ms pulse, out=2 (SW)

RESULT A: ARM accepted. Check the reply above: System Clock 20000 Hz and DIG1 about 5 Hz,
          10 ms pulse -> each timer has its own prescaler.

Running the sequence once (1 s); check OUT1 / OUT2 on a scope.
INFO: >> RUN
   OK: RUNNING - sequence started, system clock 20000 Hz
  RUN                              -> OK: RUNNING - sequence started, system clock 20000 Hz
INFO: >> STATUS
   STATUS:ARMED,TICK:20000
  STATUS                           -> STATUS:ARMED,TICK:20000
INFO: >> DIGSTAT1
   DIG0:EN=1,ACT=1,TRIG=0,START=0,STOP=1000,FREQ=5,OUT=0
  DIGSTAT1                         -> DIG0:EN=1,ACT=1,TRIG=0,START=0,STOP=1000,FREQ=5,OUT=0
INFO: >> DIGSTAT2
   DIG1:EN=1,ACT=1,TRIG=0,START=0,STOP=1000,FREQ=1000,OUT=1
  DIGSTAT2                         -> DIG1:EN=1,ACT=1,TRIG=0,START=0,STOP=1000,FREQ=1000,OUT=1

Control test: 5 Hz train on a 3 kHz clock (should always be accepted)
INFO: >> RESET
   OK: System reset - all channels cleared, defaults restored
  RESET                            -> OK: System reset - all channels cleared, defaults restored
INFO: >> SYSCLK:16:3000
   OK: System clock set to 3000 Hz
  SYSCLK:16:3000                   -> OK: System clock set to 3000 Hz
INFO: >> TRIG:8:0
   OK: Trigger mode = SOFTWARE (RUN)
  TRIG:8:0                         -> OK: Trigger mode = SOFTWARE (RUN)
INFO: >> DIG1:16:0;1000;5;10000;1
   OK: DIG1 pulse: start=0 ms stop=1000 ms freq=5 Hz width=10000 us out=1
  DIG1:16:0;1000;5;10000;1         -> OK: DIG1 pulse: start=0 ms stop=1000 ms freq=5 Hz width=10000 us out=1
INFO: >> DIG1EN:8:1
   OK: DIG1 enabled
  DIG1EN:8:1                       -> OK: DIG1 enabled
INFO: >> ARM
   OK: ARMED - GCLK4 prescaler=1 (48000000 Hz)
   System Clock: 3000 Hz (TCC0, DIV1)
   DIG1: 0.0-1000.0 ms, 5.00 Hz, 10.000 ms pulse, out=1 (SW)
  ARM                              -> OK: ARMED - GCLK4 prescaler=1 (48000000 Hz)
System Clock: 3000 Hz (TCC0, DIV1)
DIG1: 0.0-1000.0 ms, 5.00 Hz, 10.000 ms pulse, out=1 (SW)

RESULT control: accepted
  RESET                            -> OK: System reset - all channels cleared, defaults restored
INFO: >> RESET
   OK: System reset - all channels cleared, defaults restored

Copy everything above and send it back.

Process finished with exit code 0

'''