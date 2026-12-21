"""Child-process entry point for running the pipeline isolated from the UI.

The UI runs a NiceGUI/pywebview event loop; running the pipeline in the same
process makes the compute thread share the GIL (and CPU/GPU) with the foreground
webview, which is why a run crawls while the window is focused. Running it in a
separate process gives it its own GIL and scheduling — the UI's foreground
activity can no longer starve it.

Kept at repo root (not under ui/) so `spawn` re-imports only stdlib + the
pipeline here, never NiceGUI.
"""
from __future__ import annotations

import logging
import sys
from logging.handlers import QueueHandler
from typing import Any


def _performance_core_mask() -> int:
    """Affinity mask of the fastest core class, or 0 if this CPU isn't hybrid.

    Reads the real topology via GetLogicalProcessorInformationEx instead of
    assuming a core layout: every physical core reports an EfficiencyClass, and
    a hybrid CPU has more than one distinct class (Intel P-core = highest).
    Returns 0 on uniform CPUs (AMD, pre-12th-gen Intel, servers) so they are
    left alone — masking those would only remove cores.
    """
    import ctypes
    import struct

    RELATION_PROCESSOR_CORE = 0

    k = ctypes.windll.kernel32
    k.GetLogicalProcessorInformationEx.argtypes = [
        ctypes.c_ulong, ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
    length = ctypes.c_ulong(0)
    # First call always fails with ERROR_INSUFFICIENT_BUFFER, just to size it.
    k.GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, None,
                                       ctypes.byref(length))
    if not length.value:
        return 0
    buf = ctypes.create_string_buffer(length.value)
    if not k.GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, buf,
                                              ctypes.byref(length)):
        return 0

    # SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX: Relationship(u32) Size(u32) then
    # PROCESSOR_RELATIONSHIP { Flags(u8) EfficiencyClass(u8) Reserved[20]
    # GroupCount(u16) GROUP_AFFINITY[0]{ Mask(usize) Group(u16) ... } }.
    kaffinity = "<Q" if struct.calcsize("P") == 8 else "<I"  # KAFFINITY = ULONG_PTR
    by_class: dict[int, int] = {}
    off = 0
    while off + 8 <= length.value:
        relationship, size = struct.unpack_from("<II", buf, off)
        if size <= 0:
            break
        if relationship == RELATION_PROCESSOR_CORE:
            eff = struct.unpack_from("<B", buf, off + 9)[0]
            mask = struct.unpack_from(kaffinity, buf, off + 32)[0]
            group = struct.unpack_from("<H", buf, off + 32 + struct.calcsize("P"))[0]
            if group == 0:  # single-group only; >64-CPU boxes aren't the target
                by_class[eff] = by_class.get(eff, 0) | mask
        off += size

    if len(by_class) < 2:
        return 0
    return by_class[max(by_class)]


def _p_core_cpu_set_ids() -> list[int]:
    """CPU Set IDs of the fastest core class, via GetSystemCpuSetInformation.

    Each entry carries its own EfficiencyClass, LogicalProcessorIndex, and the
    Id that SetProcessDefaultCpuSets wants, so this needs no cross-reference
    against GetLogicalProcessorInformationEx. Returns [] on a uniform CPU
    (single class) or if the call fails.

    Struct layout (SYSTEM_CPU_SET_INFORMATION, CpuSetInformation variant):
    Size(u32) Type(u32) then Id(u32) Group(u16) LogicalProcessorIndex(u8)
    CoreIndex(u8) LastLevelCacheIndex(u8) NumaNodeIndex(u8) EfficiencyClass(u8)
    ...  Verified 2026-08-12 by cross-checking the recovered P-core set
    against the independently-derived _performance_core_mask() bitmask on
    this machine (i9-14900HX): both agree on logical processors 0-15.
    """
    import ctypes
    import struct

    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.GetSystemCpuSetInformation.argtypes = [
        ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong),
        ctypes.c_void_p, ctypes.c_ulong]

    length = ctypes.c_ulong(0)
    k.GetSystemCpuSetInformation(None, 0, ctypes.byref(length), k.GetCurrentProcess(), 0)
    if not length.value:
        return []
    buf = ctypes.create_string_buffer(length.value)
    if not k.GetSystemCpuSetInformation(buf, length.value, ctypes.byref(length),
                                        k.GetCurrentProcess(), 0):
        return []

    by_class: dict[int, list[int]] = {}
    off = 0
    while off + 8 <= length.value:
        size, = struct.unpack_from("<I", buf, off)
        if size <= 0:
            break
        cpu_id, = struct.unpack_from("<I", buf, off + 8)
        group, = struct.unpack_from("<H", buf, off + 12)
        eff, = struct.unpack_from("<B", buf, off + 18)
        if group == 0:  # single-group only; >64-CPU boxes aren't the target
            by_class.setdefault(eff, []).append(cpu_id)
        off += size

    if len(by_class) < 2:
        return []
    return by_class[max(by_class)]


def _disable_power_throttling() -> bool:
    """Opt this process out of EcoQoS so Windows can't pin it to a low P-state.

    Measured 2026-08-13 with _archived/perf_probes/ecoqos_probe.py: a window-less child running an
    identical single-threaded CPU loop while a browser window held focus did
    1238 work units/s under the OS default QoS vs 1593 with throttling
    explicitly disabled — the latter matching the 1607 baseline measured with a
    plain window in front. Throughput was fully restored.

    This is a third, separate mechanism from the two already handled here:
    priority class does not control it, and CPU sets control *placement*, not
    clock. GetProcessInformation reports "control=0 state=0" by default, i.e.
    the OS decides — which is exactly what this call takes away.
    """
    if sys.platform != "win32":
        return False
    import ctypes

    class _ThrottlingState(ctypes.Structure):
        _fields_ = [("Version", ctypes.c_uint32),
                    ("ControlMask", ctypes.c_uint32),
                    ("StateMask", ctypes.c_uint32)]

    PROCESS_POWER_THROTTLING = 4          # PROCESS_INFORMATION_CLASS
    EXECUTION_SPEED = 0x1                 # PROCESS_POWER_THROTTLING_EXECUTION_SPEED
    # ControlMask = "I am managing this", StateMask = 0 = "do not throttle".
    st = _ThrottlingState(Version=1, ControlMask=EXECUTION_SPEED, StateMask=0)
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.c_void_p
    # argtypes are required: without them ctypes truncates the pseudo-handle to
    # a C int and the call fails on 64-bit.
    k.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                        ctypes.c_void_p, ctypes.c_ulong]
    return bool(k.SetProcessInformation(k.GetCurrentProcess(), PROCESS_POWER_THROTTLING,
                                        ctypes.byref(st), ctypes.sizeof(st)))


def _set_high_priority() -> None:
    """Prefer the P-cores on Windows hybrid CPUs for this compute process.

    Measured 2026-07-31 (i9-14900HX): while the UI window has focus, Windows'
    hybrid scheduler places this window-less worker's threads on E-cores —
    per-capture calibration 3.7s -> 17.0s (4.6x). Priority class does NOT
    control core placement, which is why ABOVE_NORMAL had no effect.

    Primary mechanism is SetProcessDefaultCpuSets — a soft preference, not a
    hard mask: the OS can still spill onto E-cores when the P-cores are
    genuinely busy (e.g. the UI's own webview rendering while focused),
    instead of forcing this process to fight the foreground app over a fixed,
    smaller core budget. 2026-08-12: an earlier version used
    SetProcessAffinityMask (a hard restriction to P-cores only) and a report
    surfaced the *same* focus-sensitive slowdown even when run through the
    UI — the hard mask had turned "worker gets shoved onto E-cores" into
    "worker is trapped on the same P-cores the foreground webview wants",
    which is no better. SetProcessAffinityMask is kept as a fallback for
    Windows builds without CPU Sets (pre-2004) or if the soft call fails.
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes

        _disable_power_throttling()  # clock; the CPU-set work below is placement

        ids = _p_core_cpu_set_ids()
        if len(ids) >= 4:  # not hybrid, or too few P-cores to bother
            k = ctypes.windll.kernel32
            k.GetCurrentProcess.restype = ctypes.c_void_p
            k.SetProcessDefaultCpuSets.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong), ctypes.c_ulong]
            arr = (ctypes.c_ulong * len(ids))(*ids)
            if k.SetProcessDefaultCpuSets(k.GetCurrentProcess(), arr, len(ids)):
                return

        mask = _performance_core_mask()
        if bin(mask).count("1") < 4:  # not hybrid, or too few P-cores to bother
            return
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        k.SetProcessAffinityMask(k.GetCurrentProcess(), mask)
    except Exception:  # never let a perf hint break the run
        pass


def run_pipeline_child(cfg: dict[str, Any], date_str: str, kwargs: dict[str, Any],
                       log_q, result_q) -> None:
    """Run one date's pipeline; stream logs to `log_q`, a small result to `result_q`."""
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    root.addHandler(QueueHandler(log_q))
    root.setLevel(logging.INFO)
    _set_high_priority()
    try:
        import run_pipeline as base
        state = base.run_pipeline_for_date(cfg=cfg, date_str=date_str, **kwargs)
    except Exception as exc:  # report, don't crash the queue drain
        logging.getLogger(__name__).error("pipeline crashed: %s", exc, exc_info=True)
        state = {"error": str(exc)}

    # Only a small, guaranteed-picklable summary crosses the process boundary.
    # `state` is the pipeline's internal working dict — GeoDataFrames, full-
    # resolution reflectance arrays, ML-canopy artifacts, matplotlib figures —
    # multiple GB for a real run. run_monitor.py only ever reads report_path
    # and error, so forwarding all of `state` risked either a pickling failure
    # or simply exceeding the parent's res_q.get(timeout=10) while serializing
    # it — the pipeline had already finished and written its output either way,
    # but the UI reported "pipeline process exited without a result".
    report_path = state.get("report_path") if isinstance(state, dict) else None
    result: dict[str, Any] = {"report_path": str(report_path) if report_path else None}
    if isinstance(state, dict) and "error" in state:
        result["error"] = str(state["error"])
    result_q.put(result)


if __name__ == "__main__":  # self-check: report what both topology probes found
    import os

    n = os.cpu_count() or 0
    m = _performance_core_mask() if sys.platform == "win32" else 0
    ids = _p_core_cpu_set_ids() if sys.platform == "win32" else []
    assert m == 0 or bin(m).count("1") <= n, "mask wider than the CPU count"
    assert not ids or len(ids) <= n, "CPU set count wider than the CPU count"
    print(f"logical CPUs: {n}")
    print(f"perf-core mask (fallback path): {m:#x} ({bin(m).count('1')} logical)"
          if m else "uniform CPU (or probe failed) — affinity pinning skipped")
    print(f"perf-core CPU Set IDs (primary path): {ids}" if ids
          else "CPU Sets unavailable (pre-2004 Windows, or probe failed) — "
               "falls back to the affinity mask above")
    print(f"power-throttling opt-out applied: {_disable_power_throttling()}")
