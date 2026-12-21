"""Child processes of a check CLI end with it: an orphaned variant check holds the GPU for minutes, and an agent's
sandbox cannot kill it (Windows answers "access denied" to a later sandboxed shell)."""
import os

_JOB = None  # the job handle; it closes when this process ends


def _job(process, *, kill_on_close):
    """Create a job and assign the process before it can spawn children."""
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):  # JOBOBJECT_BASIC_LIMIT_INFORMATION
        _fields_ = [('per_process_time', ctypes.c_int64), ('per_job_time', ctypes.c_int64), ('flags', wintypes.DWORD),
                    ('min_set', ctypes.c_size_t), ('max_set', ctypes.c_size_t), ('processes', wintypes.DWORD),
                    ('affinity', ctypes.c_size_t), ('priority', wintypes.DWORD), ('scheduling', wintypes.DWORD)]

    class Extended(ctypes.Structure):  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
        _fields_ = [('basic', Basic), ('io', ctypes.c_uint64 * 6), ('process_memory', ctypes.c_size_t),
                    ('job_memory', ctypes.c_size_t), ('peak_process', ctypes.c_size_t), ('peak_job', ctypes.c_size_t)]

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
    kernel.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
    kernel.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    job = kernel.CreateJobObjectW(None, None)
    info = Extended()
    info.basic.flags = 0x2000 if kill_on_close else 0  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if job and kernel.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)) and kernel.AssignProcessToJobObject(job, process):
        return job
    if job:
        kernel.CloseHandle(wintypes.HANDLE(job))
    return None


def bind_children():
    global _JOB
    if os.name == 'nt' and _JOB is None:
        import ctypes
        _JOB = _job(ctypes.c_void_p(-1), kill_on_close=True)  # current process pseudo-handle
    return _JOB is not None


def resume_in_job(proc):
    """The sole thread of this CREATE_SUSPENDED process starts inside the job."""
    import ctypes
    process = ctypes.c_void_p(int(proc._handle))
    job = _job(process, kill_on_close=False)
    if not job:
        proc.kill()
        proc.wait()
        raise ctypes.WinError()
    if ctypes.windll.ntdll.NtResumeProcess(process):
        close_job(job, terminate=True)
        proc.wait()
        raise OSError("cannot resume child process")
    return job


def close_job(job, *, terminate):
    import ctypes
    handle = ctypes.c_void_p(job)
    kernel = ctypes.windll.kernel32
    try:
        if terminate:
            import time
            if not kernel.TerminateJobObject(handle, 1):
                raise ctypes.WinError()
            # JOBOBJECT_BASIC_ACCOUNTING_INFORMATION: four times, then four DWORD counts.
            class Accounting(ctypes.Structure):
                _fields_ = [('times', ctypes.c_int64 * 4), ('page_faults', ctypes.c_uint32),
                            ('total', ctypes.c_uint32), ('active', ctypes.c_uint32), ('terminated', ctypes.c_uint32)]
            info = Accounting()
            while True:
                if not kernel.QueryInformationJobObject(handle, 1, ctypes.byref(info), ctypes.sizeof(info), None):
                    raise ctypes.WinError()
                if not info.active:
                    break
                time.sleep(.005)
    finally:
        kernel.CloseHandle(handle)
