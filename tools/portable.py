"""Start the folder's editor and private Ollama server on Windows."""
from contextlib import closing, contextmanager
import ctypes
from ctypes import wintypes
import hashlib
import os
from pathlib import Path
import socket
import subprocess
import time
from http.client import HTTPConnection, HTTPException

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
PYTHON = APP / "ballontrans_pylibs_win/python.exe"
PORT = 18434
LOGS = ROOT / "logs"
CONFIG = APP / "config/config.json"
EVENT = "Local\\MangaTranslator-" + hashlib.sha256(str(ROOT).casefold().encode()).hexdigest()[:24]
kernel = ctypes.WinDLL("kernel32", use_last_error=True)


def winfun(name, argtypes, restype):
    fn = getattr(kernel, name)
    fn.argtypes, fn.restype = argtypes, restype
    return fn


handle = wintypes.HANDLE
create_event = winfun("CreateEventW", [handle, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR], handle)
close_handle = winfun("CloseHandle", [handle], wintypes.BOOL)


def environment():
    env = os.environ.copy()
    dirs = {
        "USERPROFILE": "cache/home", "HOME": "cache/home",
        "LOCALAPPDATA": "cache/local", "APPDATA": "cache/roaming",
        "TEMP": "cache/tmp", "TMP": "cache/tmp", "XDG_CACHE_HOME": "cache",
        "PIP_CACHE_DIR": "cache/pip", "UV_CACHE_DIR": "cache/uv",
        "HF_HOME": "app/data/models", "CUDA_CACHE_PATH": "cache/cuda",
        "TORCH_EXTENSIONS_DIR": "cache/torch-extensions", "QT_SHADER_CACHE_PATH": "cache/qt-shaders",
        "OLLAMA_MODELS": "models/ollama",
    }
    # These libraries default to the portable home, cache or temp directory.
    # Discard paths inherited from other installations before relying on those defaults.
    for key in ("TORCH_HOME", "TIKTOKEN_CACHE_DIR", "DATA_GYM_CACHE_DIR", "MPLCONFIGDIR",
                "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "YOLO_CONFIG_DIR", "RF_HOME",
                "OLLAMA_TMPDIR", "HUGGINGFACE_HUB_CACHE", "HF_HUB_CACHE", "TRANSFORMERS_CACHE"):
        env.pop(key, None)
    for key, dest in dirs.items():
        path = ROOT / dest
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    drive, rest = os.path.splitdrive(env["USERPROFILE"])
    env.update(HOMEDRIVE=drive, HOMEPATH=rest, BALLOONTRANS_APP_ROOT=str(APP),
               PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONNOUSERSITE="1",
               HF_HUB_OFFLINE="1", DO_NOT_TRACK="1", PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_INDEX="1",
               UV_OFFLINE="1", OLLAMA_NO_CLOUD="1", OLLAMA_HOST=f"127.0.0.1:{PORT}",
               OLLAMA_NUM_PARALLEL="1", OLLAMA_MAX_LOADED_MODELS="1",
               OLLAMA_CONTEXT_LENGTH="4096", BT_CHAPTER_GLOSSARY="1",
               NO_PROXY="127.0.0.1,localhost,::1", no_proxy="127.0.0.1,localhost,::1")
    env["PATH"] = str(PYTHON.parent) + ";" + str(PYTHON.parent / "Scripts") + ";" + env.get("PATH", "")
    return env


class IoCounters(ctypes.Structure):
    _fields_ = [(key, ctypes.c_uint64) for key in ("ro", "wo", "oo", "rb", "wb", "ob")]


class JobLimits(ctypes.Structure):
    _fields_ = [("user", ctypes.c_int64), ("job", ctypes.c_int64), ("flags", wintypes.DWORD),
                ("min_working", ctypes.c_size_t), ("max_working", ctypes.c_size_t),
                ("active", wintypes.DWORD), ("affinity", ctypes.c_size_t),
                ("priority", wintypes.DWORD), ("schedule", wintypes.DWORD)]


class ExtendedLimits(ctypes.Structure):
    _fields_ = [("limits", JobLimits), ("io", IoCounters),
                ("process_mem", ctypes.c_size_t), ("job_mem", ctypes.c_size_t),
                ("peak_process", ctypes.c_size_t), ("peak_job", ctypes.c_size_t)]


class Session:
    def __init__(self, *, busy_message: str = "本文件夹的翻译程序已在运行，请切换到已打开的窗口。") -> None:
        self.busy_message = busy_message
        self.env = environment()
        self.event = self.job = None

    def __enter__(self):
        LOGS.mkdir(exist_ok=True)
        self.event = create_event(None, True, False, EVENT)
        if not self.event:
            raise ctypes.WinError(ctypes.get_last_error())
        if ctypes.get_last_error() == 183:
            close_handle(self.event)
            raise RuntimeError(self.busy_message)
        return self

    @contextmanager
    def workers(self, keep_alive=None):
        """Own one stage's processes, including the model runner spawned by Ollama."""
        server = None
        self.job = winfun("CreateJobObjectW", [handle, wintypes.LPCWSTR], handle)(None, None)
        if not self.job:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            limits = ExtendedLimits()
            limits.limits.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            setup = winfun("SetInformationJobObject", [handle, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD], wintypes.BOOL)
            if not setup(self.job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
                raise ctypes.WinError(ctypes.get_last_error())
            if keep_alive is not None:
                server = self.start_server(keep_alive)
                self.wait_for_server(server)
            yield
        finally:
            close_handle(self.job)
            self.job = None
            if server is not None:
                server.wait(timeout=15)

    def spawn(self, cmd, log, env=None, stdin=None):
        with log.open("ab") as stream:
            process = subprocess.Popen(cmd, cwd=APP, env=env or self.env,
                stdin=stdin or subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW)
        assign = winfun("AssignProcessToJobObject", [handle, handle], wintypes.BOOL)
        if not assign(self.job, int(process._handle)):
            error = ctypes.get_last_error()
            process.terminate()
            process.wait()
            raise ctypes.WinError(error)
        return process

    def start_server(self, keep_alive):
        with socket.socket() as probe:
            probe.settimeout(1)
            if probe.connect_ex(("127.0.0.1", PORT)) == 0:
                raise RuntimeError(f"本机端口 {PORT} 已被其他进程占用。请关闭本工具后再排查。")
        return self.spawn([ROOT / "ollama/ollama.exe", "serve"], LOGS / "ollama.log",
                          dict(self.env, OLLAMA_KEEP_ALIVE=keep_alive))

    def wait_for_server(self, server: subprocess.Popen) -> None:
        for _ in range(120):
            if server.poll() is not None:
                break
            try:
                # Probe only this server. Do not follow a proxy or a redirect.
                with closing(HTTPConnection("127.0.0.1", PORT, timeout=1)) as conn:
                    conn.request("GET", "/api/version")
                    if conn.getresponse().status == 200:
                        return
            except (OSError, HTTPException):
                pass
            time.sleep(0.25)
        raise RuntimeError("本地翻译服务启动失败，请查看 logs/ollama.log。")

    def wait(self, process):
        process.wait()
        if process.returncode:
            raise RuntimeError(f"子程序退出码为 {process.returncode}，详见本文件夹 logs。")

    def editor(self, project=None):
        cmd = [PYTHON, "-m", "ballontranslator"]
        if project is not None:
            cmd += ["--proj-dir", str(project)]
        # Keep the chosen model warm between page edits; queued stages release it.
        with self.workers(keep_alive="5m"):
            self.wait(self.spawn(cmd, LOGS / "editor.log"))

    def __exit__(self, *_):
        close_handle(self.event)
