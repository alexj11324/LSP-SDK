#!/usr/bin/env python3
"""Attach to a browser-assigned Colab GPU, sync the SDK, load H3, and run local code."""

import argparse
import hashlib
import inspect
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")


def select(assignments, endpoint=None):
    available = [
        a
        for a in assignments
        if a.variant.name == "GPU" and (endpoint is None or a.endpoint == endpoint)
    ]
    if not available:
        raise SystemExit(
            "Connect a GPU in the Colab browser first. No GPU was requested."
        )
    if len(available) != 1:
        raise SystemExit(
            "Multiple GPUs are running. Select the existing session with --endpoint from colab sessions."
        )
    return available[0]


def attach(config, endpoint):
    from colab_cli.common import state
    from colab_cli.state import SessionState

    state.config_path = str(config)
    active = select(state.client.list_assignments(), endpoint)
    name = next(
        (s.name for s in state.store.list().values() if s.endpoint == active.endpoint),
        None,
    )
    if name is None:
        name = "lsp-" + hashlib.sha256(active.endpoint.encode()).hexdigest()[:12]
        # Let the CLI's own authenticated session refresh populate its private store.
        state.store.add(
            SessionState(
                name=name,
                endpoint=active.endpoint,
                token="",
                url="",
                variant=active.variant.name,
                accelerator=active.accelerator.value,
                machine_shape=active.machine_shape.name,
            )
        )
    session = state.get_session(name)
    if session.endpoint != active.endpoint:
        raise SystemExit("Colab assignment changed. No code was sent.")
    print("Using existing Colab GPU", session.accelerator, "as", name, flush=True)
    return session


def bundle(path, root=ROOT):
    files = [
        root / "pyproject.toml",
        root / "LICENSE",
        root / "NOTICE",
        root / "src/lsp/whitebox.LICENSE",
    ]
    for package in ("lsp", "lsp_client"):
        pkg_root = root / "src" / package
        for candidate in sorted(pkg_root.rglob("*.py")):
            if "__pycache__" in candidate.relative_to(pkg_root).parts:
                continue
            files.append(candidate)
    with zipfile.ZipFile(path, "w") as archive:
        for file in files:
            rel_parents = file.relative_to(root).parents
            if (
                file.is_symlink()
                or not file.is_file()
                or any((root / p).is_symlink() for p in rel_parents if p != Path("."))
            ):
                raise ValueError("expected regular SDK source files")
            info = zipfile.ZipInfo(file.relative_to(root).as_posix())
            archive.writestr(
                info, file.read_bytes(), compress_type=zipfile.ZIP_DEFLATED
            )
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bundle_scripts(path, script, extras=()):
    """Package a local entry script and sibling --extra files deterministically."""
    entry = Path(script)
    if entry.is_symlink() or not entry.is_file() or entry.suffix != ".py":
        raise ValueError("expected an existing regular Python script")
    entries = {}

    def register(file):
        item = Path(file)
        if item.is_symlink() or not item.is_file():
            raise ValueError(f"expected an existing regular file: {item.name}")
        name = item.name
        if not name or name in (".", "..") or "/" in name or "\\" in name:
            raise ValueError(f"invalid script bundle filename: {name!r}")
        resolved = item.resolve()
        if name in entries:
            if entries[name].resolve() != resolved:
                raise ValueError(f"duplicate filename in script bundle: {name}")
            return
        entries[name] = item

    register(entry)
    for extra in extras:
        register(extra)
    with zipfile.ZipFile(path, "w") as archive:
        for name in sorted(entries):
            info = zipfile.ZipInfo(name)
            archive.writestr(
                info,
                entries[name].read_bytes(),
                compress_type=zipfile.ZIP_DEFLATED,
            )
    return hashlib.sha256(path.read_bytes()).hexdigest(), entry.name


def upload_archive(client, local_path, remote_name):
    """Upload a content-addressed archive to /content unless already present."""
    if any(
        item["name"] == remote_name for item in client.list_dir("content")["content"]
    ):
        return False
    client.upload(str(local_path), "content/" + remote_name)
    return True


def prepare(
    digest,
    mode,
    *,
    base_dir="/content/lsp-sdk-8",
    archive_dir="/content",
):
    """Runs via colab exec in the attached kernel. Keep model state between calls."""
    import errno
    import gc
    import hashlib
    import importlib.metadata as meta
    import io
    import os
    import re
    import stat
    import subprocess
    import sys
    import tomllib
    import zipfile
    from pathlib import Path, PureWindowsPath

    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError(f"invalid SDK digest: {digest!r}")

    base = Path(base_dir).resolve()
    root = base / digest
    archive = Path(archive_dir).resolve() / ("lsp-" + digest + ".zip")
    open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(archive, open_flags)
    except OSError as exc:
        if exc.errno in (errno.ELOOP, getattr(errno, "EMLINK", -1)):
            raise ValueError("refusing symlink SDK archive") from exc
        raise ValueError("unable to open regular SDK archive") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("expected a regular SDK archive file")
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            raw = stream.read()
    finally:
        if fd >= 0:
            os.close(fd)
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("SDK transfer digest mismatch")

    with zipfile.ZipFile(io.BytesIO(raw)) as bundle:
        entries = bundle.infolist()
        if not entries:
            raise ValueError("empty SDK archive")
        validated = []
        seen_files = set()
        for info in entries:
            mode_bits = info.external_attr >> 16
            if stat.S_ISLNK(mode_bits):
                raise ValueError(
                    f"unsafe symlink entry in SDK archive: {info.filename!r}"
                )
            if stat.S_IFMT(mode_bits) not in (0, stat.S_IFREG, stat.S_IFDIR):
                raise ValueError(
                    f"unsafe special entry in SDK archive: {info.filename!r}"
                )
            name = info.filename
            is_dir = info.is_dir()
            if (
                not name
                or "\x00" in name
                or "\\" in name
                or name.startswith("/")
                or PureWindowsPath(name).drive
                or re.match(r"^[A-Za-z]:", name)
            ):
                raise ValueError(f"unsafe SDK archive entry: {name!r}")
            trimmed = name[:-1] if is_dir else name
            if not trimmed or trimmed.endswith("/"):
                raise ValueError(f"unsafe SDK archive entry: {name!r}")
            parts = trimmed.split("/")
            if any(
                not part
                or part in (".", "..")
                or "\\" in part
                or re.match(r"^[A-Za-z]:", part)
                for part in parts
            ):
                raise ValueError(f"unsafe SDK archive entry: {name!r}")
            if not is_dir:
                key = tuple(parts)
                if key in seen_files:
                    raise ValueError(f"duplicate SDK archive entry: {name!r}")
                seen_files.add(key)
            validated.append((parts, is_dir, info))

        base.mkdir(parents=True, exist_ok=True)
        dir_flags = (
            os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        )
        file_flags = (
            os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
        )
        if os.open in os.supports_dir_fd and os.mkdir in os.supports_dir_fd:
            base_fd = os.open(base, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            root_fd = -1
            try:
                try:
                    os.mkdir(digest, 0o700, dir_fd=base_fd)
                except FileExistsError:
                    pass
                try:
                    root_fd = os.open(digest, dir_flags, dir_fd=base_fd)
                except OSError as exc:
                    raise ValueError(
                        "unsafe symlink or non-directory at SDK extraction root"
                    ) from exc
                for parts, is_dir, info in validated:
                    cur_fd = root_fd
                    opened_fds = []
                    try:
                        for part in parts if is_dir else parts[:-1]:
                            try:
                                os.mkdir(part, 0o700, dir_fd=cur_fd)
                            except FileExistsError:
                                pass
                            try:
                                cur_fd = os.open(part, dir_flags, dir_fd=cur_fd)
                            except OSError as exc:
                                raise ValueError(
                                    f"unsafe symlink or non-directory in SDK extraction path: {part!r}"
                                ) from exc
                            opened_fds.append(cur_fd)
                        if not is_dir:
                            try:
                                out_fd = os.open(
                                    parts[-1], file_flags, 0o600, dir_fd=cur_fd
                                )
                            except OSError as exc:
                                raise ValueError(
                                    f"unsafe symlink or non-regular target in SDK extraction: {info.filename!r}"
                                ) from exc
                            try:
                                if not stat.S_ISREG(os.fstat(out_fd).st_mode):
                                    raise ValueError(
                                        f"unsafe non-regular target in SDK extraction: {info.filename!r}"
                                    )
                                with os.fdopen(out_fd, "wb") as out_stream:
                                    out_fd = -1
                                    out_stream.write(bundle.read(info))
                            finally:
                                if out_fd >= 0:
                                    os.close(out_fd)
                    finally:
                        for opened in reversed(opened_fds):
                            os.close(opened)
            finally:
                if root_fd >= 0:
                    os.close(root_fd)
                os.close(base_fd)
        else:
            if root.is_symlink() or (root.exists() and not root.is_dir()):
                raise ValueError(
                    "unsafe symlink or non-directory at SDK extraction root"
                )
            root.mkdir(mode=0o700, exist_ok=True)
            for parts, is_dir, info in validated:
                cur = root
                for part in parts if is_dir else parts[:-1]:
                    cur = cur / part
                    if cur.is_symlink() or (cur.exists() and not cur.is_dir()):
                        raise ValueError(
                            f"unsafe symlink or non-directory in SDK extraction path: {part!r}"
                        )
                    cur.mkdir(mode=0o700, exist_ok=True)
                if not is_dir:
                    dest = cur / parts[-1]
                    if dest.is_symlink():
                        raise ValueError(
                            f"unsafe symlink or non-regular target in SDK extraction: {info.filename!r}"
                        )
                    try:
                        out_fd = os.open(dest, file_flags, 0o600)
                    except OSError as exc:
                        raise ValueError(
                            f"unsafe symlink or non-regular target in SDK extraction: {info.filename!r}"
                        ) from exc
                    try:
                        if not stat.S_ISREG(os.fstat(out_fd).st_mode):
                            raise ValueError(
                                f"unsafe non-regular target in SDK extraction: {info.filename!r}"
                            )
                        with os.fdopen(out_fd, "wb") as out_stream:
                            out_fd = -1
                            out_stream.write(bundle.read(info))
                    finally:
                        if out_fd >= 0:
                            os.close(out_fd)
    os.environ.update(
        LSP_H3_COMMUNITY_ONLY="1",
        USE_TF="0",
        USE_FLAX="0",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    cache = globals().setdefault("_lsp_colab", {})
    deps = base / "deps"
    if str(deps) not in sys.path:
        sys.path.insert(0, str(deps))
    if cache.get("digest") != digest:
        old = cache.get("src")
        if old in sys.path:
            sys.path.remove(old)
        src = str(root / "src")
        sys.path.insert(0, src)
        for attr in ("last_traceback", "last_value", "last_exc"):
            if hasattr(sys, attr):
                setattr(sys, attr, None)
        for name in tuple(sys.modules):
            if name.partition(".")[0] in ("lsp", "lsp_client"):
                del sys.modules[name]
        cache.update(src=src, digest=digest)
    print("SDK", digest[:12], "ready", flush=True)
    if mode == "sync":
        return
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("the selected Colab GPU does not support BF16")
    gpu = torch.cuda.get_device_properties(0)
    print(gpu.name, "community H3", mode, flush=True)
    extras = tomllib.loads((root / "pyproject.toml").read_text())["project"][
        "optional-dependencies"
    ]
    from packaging.requirements import Requirement

    requirements = [
        Requirement(v)
        for v in extras["gpu"] + (extras["int8"] if mode == "model" else [])
    ]
    install = []
    for req in requirements:
        try:
            if meta.version(req.name) in req.specifier:
                continue
        except meta.PackageNotFoundError:
            pass
        if req.name in ("torch", "torchvision") or req.name in sys.modules:
            raise RuntimeError(
                f"Colab runtime already has an incompatible {req.name}, expected {req}"
            )
        install.append(str(req))
    if install:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--quiet",
                "--disable-pip-version-check",
                "--target",
                str(deps),
                "--upgrade",
                "--no-deps",
                *install,
            ],
            check=True,
        )
        import importlib

        importlib.invalidate_caches()
    import lsp
    from lsp.community import (
        community_source,
        load_community_pipeline,
        load_community_vae,
    )

    model = lsp.MODELS["minimax-h3"]
    key = (
        mode,
        community_source()["revision"],
        tuple(
            (path.name, hashlib.sha256(path.read_bytes()).digest())
            for path in sorted((root / "src/lsp").glob("*.py"))
        ),
    )
    if cache.get("key") != key:
        for attr in ("last_traceback", "last_value", "last_exc"):
            if hasattr(sys, attr):
                setattr(sys, attr, None)
        for name in ("lsp_vae", "lsp_runtime"):
            globals().pop(name, None)
        cache.pop("model", None)
        cache.pop("key", None)
        gc.collect()
        torch.cuda.empty_cache()
        component = (
            load_community_vae() if mode == "vae" else load_community_pipeline(model)
        )
        cache.update(key=key, model=component)
    else:
        print("Reusing loaded H3 components", flush=True)
    runtime = lsp.Runtime.local(model.id, model.revision, int8_offload=mode == "model")
    if mode != "vae":
        runtime.adapter.pipe = cache["model"]
    globals().update(
        lsp=lsp,
        lsp_runtime=runtime,
        lsp_vae=cache["model"] if mode == "vae" else runtime.adapter.pipe.vae,
    )
    print("Ready", mode, "SDK", digest[:12], flush=True)


def run_script(
    script_digest,
    entry_name,
    argv=(),
    *,
    base_dir="/content/lsp-sdk-8/scripts",
    archive_dir="/content",
):
    """Runs via colab exec in the attached kernel after prepare()."""
    import errno
    import hashlib
    import io
    import os
    import re
    import runpy
    import stat
    import sys
    import zipfile
    from pathlib import Path, PureWindowsPath

    if not isinstance(script_digest, str) or not re.fullmatch(
        r"[0-9a-f]{64}", script_digest
    ):
        raise ValueError(f"invalid script digest: {script_digest!r}")
    if (
        not isinstance(entry_name, str)
        or not entry_name
        or entry_name in (".", "..")
        or "/" in entry_name
        or "\\" in entry_name
        or "\x00" in entry_name
        or PureWindowsPath(entry_name).drive
        or re.match(r"^[A-Za-z]:", entry_name)
        or Path(entry_name).name != entry_name
    ):
        raise ValueError(f"invalid remote script entry: {entry_name!r}")

    base = Path(base_dir).resolve()
    root = base / script_digest
    archive = Path(archive_dir).resolve() / ("lsp-run-" + script_digest + ".zip")
    open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(archive, open_flags)
    except OSError as exc:
        if exc.errno in (errno.ELOOP, getattr(errno, "EMLINK", -1)):
            raise ValueError("refusing symlink script archive") from exc
        raise ValueError("unable to open regular script archive") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("expected a regular script archive file")
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            raw = stream.read()
    finally:
        if fd >= 0:
            os.close(fd)
    if hashlib.sha256(raw).hexdigest() != script_digest:
        raise ValueError("script transfer digest mismatch")

    with zipfile.ZipFile(io.BytesIO(raw)) as bundle:
        entries = bundle.infolist()
        if not entries:
            raise ValueError("missing remote script entry in archive")
        validated = []
        seen = set()
        for info in entries:
            mode_bits = info.external_attr >> 16
            if stat.S_ISLNK(mode_bits):
                raise ValueError(
                    f"unsafe symlink entry in script archive: {info.filename!r}"
                )
            if stat.S_IFMT(mode_bits) not in (0, stat.S_IFREG):
                raise ValueError(f"unsafe script archive entry: {info.filename!r}")
            member = info.filename
            if (
                info.is_dir()
                or not member
                or member in (".", "..")
                or "/" in member
                or "\\" in member
                or "\x00" in member
                or PureWindowsPath(member).drive
                or re.match(r"^[A-Za-z]:", member)
                or Path(member).name != member
            ):
                raise ValueError(f"unsafe script archive entry: {member!r}")
            if member in seen:
                raise ValueError(f"duplicate script archive entry: {member!r}")
            seen.add(member)
            validated.append((member, info))
        if entry_name not in seen:
            raise ValueError("missing remote script entry in archive")

        base.mkdir(parents=True, exist_ok=True)
        dir_flags = (
            os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        )
        file_flags = (
            os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
        )
        if os.open in os.supports_dir_fd and os.mkdir in os.supports_dir_fd:
            base_fd = os.open(base, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            root_fd = -1
            try:
                try:
                    os.mkdir(script_digest, 0o700, dir_fd=base_fd)
                except FileExistsError:
                    pass
                try:
                    root_fd = os.open(script_digest, dir_flags, dir_fd=base_fd)
                except OSError as exc:
                    raise ValueError(
                        "unsafe symlink or non-directory at script extraction root"
                    ) from exc
                for member, info in validated:
                    try:
                        out_fd = os.open(member, file_flags, 0o600, dir_fd=root_fd)
                    except OSError as exc:
                        raise ValueError(
                            f"unsafe symlink or non-regular target in script extraction: {member!r}"
                        ) from exc
                    try:
                        if not stat.S_ISREG(os.fstat(out_fd).st_mode):
                            raise ValueError(
                                f"unsafe non-regular target in script extraction: {member!r}"
                            )
                        with os.fdopen(out_fd, "wb") as out_stream:
                            out_fd = -1
                            out_stream.write(bundle.read(info))
                    finally:
                        if out_fd >= 0:
                            os.close(out_fd)
            finally:
                if root_fd >= 0:
                    os.close(root_fd)
                os.close(base_fd)
        else:
            if root.is_symlink() or (root.exists() and not root.is_dir()):
                raise ValueError(
                    "unsafe symlink or non-directory at script extraction root"
                )
            root.mkdir(mode=0o700, exist_ok=True)
            for member, info in validated:
                dest = root / member
                if dest.is_symlink():
                    raise ValueError(
                        f"unsafe symlink or non-regular target in script extraction: {member!r}"
                    )
                try:
                    out_fd = os.open(dest, file_flags, 0o600)
                except OSError as exc:
                    raise ValueError(
                        f"unsafe symlink or non-regular target in script extraction: {member!r}"
                    ) from exc
                try:
                    if not stat.S_ISREG(os.fstat(out_fd).st_mode):
                        raise ValueError(
                            f"unsafe non-regular target in script extraction: {member!r}"
                        )
                    with os.fdopen(out_fd, "wb") as out_stream:
                        out_fd = -1
                        out_stream.write(bundle.read(info))
                finally:
                    if out_fd >= 0:
                        os.close(out_fd)

    target_path = root / entry_name
    try:
        target_st = os.lstat(target_path)
    except OSError as exc:
        raise ValueError("invalid remote script entry") from exc
    if stat.S_ISLNK(target_st.st_mode) or not stat.S_ISREG(target_st.st_mode):
        raise ValueError("invalid remote script entry")
    target = target_path.resolve()
    if target.parent != root.resolve():
        raise ValueError("invalid remote script entry")
    old_argv = sys.argv
    base_resolved = base.resolve()
    for mod_name, mod in list(sys.modules.items()):
        mod_file = getattr(mod, "__file__", None)
        if not mod_file:
            continue
        try:
            Path(mod_file).resolve().relative_to(base_resolved)
        except ValueError:
            continue
        sys.modules.pop(mod_name, None)
    root_str = str(root)
    inserted = root_str not in sys.path
    if inserted:
        sys.path.insert(0, root_str)
    sys.argv = [str(target), *[str(arg) for arg in argv]]
    try:
        runpy.run_path(str(target), init_globals=globals(), run_name="__main__")
    except SystemExit as exc:
        if exc.code not in (None, 0):
            raise
    finally:
        sys.argv = old_argv
        if inserted and root_str in sys.path:
            sys.path.remove(root_str)


def build_program(digest, mode, *, script_digest=None, entry_name=None, argv=()):
    """Compose the Python snippet sent to colab exec."""
    if not isinstance(digest, str) or not _DIGEST_RE.fullmatch(digest):
        raise ValueError(f"invalid SDK digest: {digest!r}")
    program = inspect.getsource(prepare) + f"\nprepare({digest!r}, {mode!r})\n"
    if script_digest is not None:
        if not isinstance(script_digest, str) or not _DIGEST_RE.fullmatch(
            script_digest
        ):
            raise ValueError(f"invalid script digest: {script_digest!r}")
        if not entry_name:
            raise ValueError("entry_name is required when script_digest is set")
        args = tuple(str(arg) for arg in argv)
        program += (
            "\n"
            + inspect.getsource(run_script)
            + f"\nrun_script({script_digest!r}, {entry_name!r}, {args!r})\n"
        )
    return program


def run(
    session,
    *,
    executable,
    config,
    mode="model",
    script=None,
    extras=(),
    argv=(),
    root=ROOT,
    client=None,
    timeout=1800,
    runner=subprocess.run,
):
    """Sync the SDK (and optional script + sibling extras) and execute on Colab."""
    if extras and script is None:
        raise ValueError("extras require a script to run")
    if argv and script is None:
        raise ValueError("script arguments require a script to run")
    if client is None:
        from colab_cli.contents import ContentsClient

        client = ContentsClient(session)
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / "sdk.zip"
        digest = bundle(target, root=root)
        if upload_archive(client, target, f"lsp-{digest}.zip"):
            print("Synced SDK", digest[:12], flush=True)
        script_digest = entry_name = None
        if script is not None:
            script_archive = Path(folder) / "scripts.zip"
            script_digest, entry_name = bundle_scripts(
                script_archive, script, extras=extras
            )
            if upload_archive(client, script_archive, f"lsp-run-{script_digest}.zip"):
                print("Synced scripts", script_digest[:12], flush=True)
        program = build_program(
            digest,
            mode,
            script_digest=script_digest,
            entry_name=entry_name,
            argv=argv,
        )
        cmd = [
            executable,
            "--config",
            str(config),
            "exec",
            "-s",
            session.name,
            "--timeout",
            str(timeout),
        ]
        return runner(cmd, input=program, text=True, check=True)


def parse_args(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw:
        split = raw.index("--")
        cli_argv, pass_through = raw[:split], raw[split + 1 :]
    else:
        cli_argv, pass_through = raw, []
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Forward CLI arguments to --run after '--' or with --run-args.",
    )
    parser.add_argument(
        "--endpoint", help="existing Colab endpoint, required with several GPUs"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path.home() / ".config/colab-cli/lsp-sessions.json",
    )
    parser.add_argument("--mode", choices=("model", "vae", "sync"), default="model")
    parser.add_argument(
        "--run", type=Path, help="local Python file to execute on that GPU"
    )
    parser.add_argument(
        "--extra",
        type=Path,
        action="append",
        default=[],
        help="sibling file to sync alongside --run (repeatable)",
    )
    parser.add_argument(
        "--run-args",
        nargs=argparse.REMAINDER,
        default=None,
        help="arguments forwarded to --run via sys.argv (alternative to '-- ...')",
    )
    opts = parser.parse_args(cli_argv)
    if opts.run_args is not None and pass_through:
        parser.error("use either --run-args or -- to pass script arguments, not both")
    script_args = pass_through if opts.run_args is None else list(opts.run_args)
    if opts.run is not None:
        if opts.run.is_symlink() or not opts.run.is_file() or opts.run.suffix != ".py":
            parser.error("provide an existing Python file")
    else:
        if opts.extra:
            parser.error("--extra requires --run")
        if script_args:
            parser.error("script arguments require --run")
    for extra in opts.extra:
        if extra.is_symlink() or not extra.is_file():
            parser.error(f"provide an existing regular file for --extra: {extra}")
    opts.script_args = tuple(script_args)
    return opts


def format_error(exc):
    """Mask transport exceptions so private Colab URLs or tokens never leak."""
    return (
        f"Colab attach/sync failed ({type(exc).__name__}). "
        "Check the active browser session and CLI account."
    )


def main(argv=None):
    opts = parse_args(argv)
    executable = shutil.which("colab")
    if not executable:
        raise SystemExit(
            "install google-colab-cli and sign in with the browser account first"
        )
    if argv is None:
        python = Path(executable).resolve().with_name("python")
        if python.is_file() and Path(sys.executable).parent != python.parent:
            os.execv(
                str(python),
                [str(python), str(Path(__file__).resolve()), *sys.argv[1:]],
            )
    config = opts.config.expanduser().resolve()
    session = attach(config, opts.endpoint)
    run(
        session,
        executable=executable,
        config=config,
        mode=opts.mode,
        script=opts.run,
        extras=opts.extra,
        argv=opts.script_args,
    )


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode) from None
    except Exception as exc:  # noqa: BLE001 - never expose private transport URLs
        # The CLI transport can include private URLs in exception messages.
        raise SystemExit(format_error(exc)) from None
