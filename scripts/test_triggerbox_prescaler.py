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
['SYSCLK:16:1000', 'TRIG:8:0', 'DIG1:16:0;455;10;10000;1', 'DIG1EN:8:1'] [0, 100, 200, 300, 400]
INFO: >> RESET
   OK: System reset - all channels cleared, defaults restored
INFO: >> SYSCLK:16:1000
   OK: System clock set to 1000 Hz
INFO: >> TRIG:8:0
   OK: Trigger mode = SOFTWARE (RUN)
INFO: >> DIG1:16:0;455;10;10000;1
   OK: DIG1 pulse: start=0 ms stop=455 ms freq=10 Hz width=10000 us out=1
INFO: >> DIG1EN:8:1
   OK: DIG1 enabled
INFO: >> ARM
   OK: ARMED - GCLK4 prescaler=1 (48000000 Hz)
   System Clock: 1000 Hz (TCC0, DIV1)
   DIG1: 0.0-455.0 ms, 10.00 Hz, 10.000 ms pulse, out=1 (SW)
INFO: >> RUN
   OK: RUNNING - sequence started, system clock 1000 Hz
INFO: >> STATUS
   STATUS:RUNNING,TICK:57
INFO: >> STATUS
   STATUS:RUNNING,TICK:222
INFO: >> STATUS
   STATUS:RUNNING,TICK:381
INFO: >> STATUS
   STATUS:ARMED,TICK:455
INFO:    done: STATUS ARMED, TICK 455
INFO: >> RESET
   OK: System reset - all channels cleared, defaults restored
INFO: >> SYSCLK:16:10000
   OK: System clock set to 10000 Hz
INFO: >> TRIG:8:0
   OK: Trigger mode = SOFTWARE (RUN)
INFO: >> DIG1:16:10;95;100;200;1
   OK: DIG1 pulse: start=10 ms stop=95 ms freq=100 Hz width=200 us out=1
INFO: >> DIG1EN:8:1
   OK: DIG1 enabled
INFO: >> DIGTRIG3:16:0;101;3
   OK: DIG3 trigger: start=0 ms stop=101 ms out=3
INFO: >> DIG3EN:8:1
   OK: DIG3 enabled
INFO: >> ANA1:16:0;500;2500
   OK: ANA1 fixed: start=0 ms stop=0 ms voltage=2500 mV
INFO: >> ANA1EN:8:1
   OK: ANA1 enabled
INFO: >> ANARAMP2:16:0;1000;0;5000
   OK: ANA2 ramp: start=0 ms stop=0 ms 0->5000 mV
INFO: >> ANA2EN:8:1
   OK: ANA2 enabled
INFO: >> ARM
   OK: ARMED - GCLK4 prescaler=1 (48000000 Hz)
   System Clock: 10000 Hz (TCC0, DIV1)
   DIG1: 10.0-95.0 ms, 100.00 Hz, 0.200 ms pulse, out=1 (SW)
   DIG3 TRIG: 0.0-101.0 ms, out=3
   ANA1: 0.0-500.0 ms, 2.500 V
   ANA2 RAMP: 0.0-1000.0 ms, 0.000-5.000 V
INFO: >> RUN
   OK: RUNNING - sequence started, system clock 10000 Hz
INFO: >> STATUS
   STATUS:RUNNING,TICK:595
INFO: >> STATUS
   STATUS:RUNNING,TICK:2224
INFO: >> STATUS
   STATUS:RUNNING,TICK:3826
INFO: >> STATUS
   STATUS:RUNNING,TICK:5425
INFO: >> STATUS
   STATUS:RUNNING,TICK:7035
INFO: >> STATUS
   STATUS:RUNNING,TICK:8622
INFO: >> STATUS
   STATUS:ARMED,TICK:10000
INFO:    done: STATUS ARMED, TICK 10000
INFO: >> STOP
   OK: STOPPED at 10000 (1000 ms)

Process finished with exit code 0
'''