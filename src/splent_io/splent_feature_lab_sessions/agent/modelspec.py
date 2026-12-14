"""What a model is and which runtime can serve it.

Shared by the machines' agent (spark_sessions.py, which finds it beside
itself) and the portal. Standard library only.

A booked model is named ``org/model``, ``org/model@branch`` or
``org/repo-GGUF:QUANT``. Its *facts* say what decides who can serve it, read
from its files, on a machine's disk or on the Hugging Face Hub:

* safetensors: the ``architectures`` and ``model_type`` of config.json;
* GGUF: ``general.architecture``, ``tokenizer.ggml.pre`` and whether it pools
  (an embedding model), from the header of its first file. On the Hub only
  the first megabytes of it are read, by HTTP Range.

The facts also list the files a machine needs (``files``, with their sizes)
and the commit they come from, so installing a model is copying exactly
those, from the other machine or from the Hub.

A *runtime* is a model server image (vLLM, llama.cpp), described as data in
runtimes.json: its image pinned by digest, the format it serves and its
family. Its *capabilities* are read from the image by the agent: the
architectures that vLLM's registry and its transformers know, or the
architectures and pre-tokenizers of the llama.cpp commit it was built from.
``choose`` picks the first runtime that can serve a model and says why none
can; ``extra_args`` adds the options the rules (data as well) give a model.
Nothing here knows a model family by name: a new one is a line of data.
"""

import json
import os
import re
import struct
import urllib.error
import urllib.parse
import urllib.request

HUB = "https://huggingface.co"

#: A booked model: ``org/model``, ``org/model@branch`` or
#: ``org/repo-GGUF:QUANT`` (the portal checks it before it gets here).
NAME = re.compile(
    r"^(?P<repo>[A-Za-z0-9][\w.-]{0,95}/[\w.-]{1,95})"
    r"(?::(?P<quant>[\w.-]{1,60})|@(?P<revision>[\w.-]{1,100}))?$"
)
SPLIT = re.compile(r"-(\d{5})-of-(\d{5})$", re.I)
QUANT_AT_END = re.compile(r"(?:UD-)?(?:I?Q\d\w*|TQ\d\w*|MXFP4\w*|BF16|F16|F32)$", re.I)
WEIGHTS = (".safetensors", ".bin", ".pt")
#: Weights in a format no runtime here reads, or copies of the weights for
#: other tools: never installed.
NOT_INSTALLED = re.compile(
    r"(^|/)(original|onnx|openvino|coreml|tflite|flax_model|ov)/"
    r"|\.(onnx|onnx_data|msgpack|h5|ot|mlmodel|tflite|ckpt|pth|gguf)$",
    re.I,
)
#: The multimodal projector llama-server loads beside a GGUF model, in the
#: order it is preferred when there are several.
MMPROJ_ORDER = ("f16", "bf16", "f32", "q8_0")


def split_name(name):
    """(repo, GGUF quantisation, branch) of a booked model; the last two
    empty when it has none."""
    m = NAME.match(name or "")
    if not m:
        return name or "", "", ""
    return m["repo"], m["quant"] or "", m["revision"] or ""


def gguf_tag(path, repo):
    """The quantisation a GGUF file of ``repo`` belongs to, as
    ``llama-server -hf repo:TAG`` names it; None for what is not a model
    file. The portal's model_memory works it out the same way."""
    file = path.replace(os.sep, "/").rsplit("/", 1)[-1]
    if not file.lower().endswith(".gguf") or "mmproj" in file.lower():
        return None
    stem = SPLIT.sub("", file[:-5])
    base = re.sub(r"[-_.]gguf$", "", repo.split("/", 1)[-1], flags=re.I)
    if stem.lower().startswith(base.lower() + "-") and len(stem) > len(base) + 1:
        return stem[len(base) + 1 :]
    found = QUANT_AT_END.search(stem)
    if found:
        return found.group(0)
    path = path.replace(os.sep, "/")
    return path.rsplit("/", 2)[-2] if "/" in path else stem


def is_mmproj(path):
    file = path.replace(os.sep, "/").rsplit("/", 1)[-1].lower()
    return file.endswith(".gguf") and "mmproj" in file


def gguf_groups(paths, repo):
    """{tag: [its files]} of the GGUF quantisations among ``paths`` that
    have every part (a split one, all of them)."""
    groups, parts = {}, {}
    for rel in sorted(paths):
        tag = gguf_tag(rel, repo)
        if not tag:
            continue
        groups.setdefault(tag, []).append(rel)
        split = SPLIT.search(rel[:-5])
        parts[tag] = int(split.group(2)) if split else 1
    return {tag: files for tag, files in groups.items() if len(files) >= parts[tag]}


def mmproj_of(paths):
    """The projector to load beside a GGUF model, of those in ``paths``."""
    found = sorted(p for p in paths if is_mmproj(p))
    for kind in MMPROJ_ORDER:
        for path in found:
            if re.search(rf"(^|[-_.]){kind}([-_.]|$)", path.rsplit("/", 1)[-1].lower()):
                return path
    return found[0] if found else ""


# -- GGUF headers --------------------------------------------------------------


class Short(ValueError):
    """The bytes end before the header does: read more of the file."""


_SCALAR = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}
_STRING, _ARRAY = 8, 9


def gguf_metadata(data):
    """The metadata of a GGUF file from its first bytes: scalars and strings
    by key (arrays, such as the vocabulary, are skipped). Raises Short when
    ``data`` ends first and ValueError when it is not GGUF."""
    if len(data) < 24:
        raise Short("header")
    if data[:4] != b"GGUF":
        raise ValueError("not a GGUF file")
    (version,) = struct.unpack_from("<I", data, 4)
    if version < 2:
        raise ValueError(f"GGUF version {version} is too old")
    at = 8
    _tensors, count = struct.unpack_from("<QQ", data, at)
    at += 16

    def take(fmt):
        nonlocal at
        size = struct.calcsize(fmt)
        if at + size > len(data):
            raise Short("value")
        (value,) = struct.unpack_from(fmt, data, at)
        at += size
        return value

    def text():
        nonlocal at
        n = take("<Q")
        if at + n > len(data):
            raise Short("string")
        value = data[at : at + n].decode("utf-8", "replace")
        at += n
        return value

    def skip(kind):
        nonlocal at
        if kind == _STRING:
            n = take("<Q")
            at += n
        elif kind == _ARRAY:
            inner, n = take("<I"), take("<Q")
            if inner in _SCALAR:
                at += n * struct.calcsize(_SCALAR[inner])
            else:
                for _ in range(n):
                    skip(inner)
        elif kind in _SCALAR:
            at += struct.calcsize(_SCALAR[kind])
        else:
            raise ValueError(f"unknown GGUF value type {kind}")
        if at > len(data):
            raise Short("array")

    found = {}
    for _ in range(count):
        key = text()
        kind = take("<I")
        if kind == _STRING:
            found[key] = text()
        elif kind in _SCALAR:
            found[key] = take(_SCALAR[kind])
        else:
            skip(kind)
    return found


def read_gguf(read_prefix, first=4 * 2**20, most=128 * 2**20):
    """gguf_metadata of a file given ``read_prefix(n)``, its first ``n``
    bytes: reading twice as much each time the header goes on."""
    size = first
    while True:
        data = read_prefix(size)
        try:
            return gguf_metadata(data)
        except Short:
            if len(data) < size or size >= most:
                raise
            size *= 2


# -- facts ---------------------------------------------------------------------


def _weights_to_install(files, index):
    """The weights of a safetensors (or older .bin) model a server reads:
    those its index names, else every top-level weights file."""
    named = set(index.values()) if isinstance(index, dict) else set()
    if named:
        return {f for f in files if f in named}
    top = [f for f in files if "/" not in f]
    for ext in (".safetensors", ".bin", ".pt"):
        found = {f for f in top if f.endswith(ext)}
        if found:
            return found
    return set()


def facts_from(name, files, read_json, read_prefix, commit=""):
    """The facts of model ``name`` given the files of its repo at a commit
    (``files``: {path: size}), ``read_json(path)`` (a dict, or None) and
    ``read_prefix(path, n)`` (a file's first ``n`` bytes). Raises
    LookupError when the repo has nothing of what was booked."""
    repo, quant, _revision = split_name(name)
    files = {str(p): int(s or 0) for p, s in files.items()}
    base = {
        "name": name,
        "commit": commit,
        "has": sorted({p.rsplit("/", 1)[-1] for p in files}),
    }
    if quant:
        groups = {t.lower(): fs for t, fs in gguf_groups(files, repo).items()}
        chosen = groups.get(quant.lower())
        if not chosen:
            raise LookupError(f"{repo} has no complete GGUF files for {quant}")
        first = chosen[0]
        meta = read_gguf(lambda n: read_prefix(first, n))
        arch = str(meta.get("general.architecture") or "")
        mmproj = mmproj_of(files)
        install = list(chosen) + ([mmproj] if mmproj else [])
        return {
            **base,
            "format": "gguf",
            "gguf_arch": arch,
            "pre_tokenizer": str(meta.get("tokenizer.ggml.pre") or ""),
            "pooling": bool(meta.get(f"{arch}.pooling_type")),
            "main": first,
            "mmproj": mmproj,
            "files": {p: files[p] for p in install},
            "bytes": sum(files[p] for p in install),
        }
    config = read_json("config.json") if "config.json" in files else None
    config = config if isinstance(config, dict) else {}
    index = None
    for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        if index_name in files:
            found = read_json(index_name)
            index = found.get("weight_map") if isinstance(found, dict) else None
            break
    weights = _weights_to_install(files, index)
    if not weights:
        raise LookupError(f"{repo} has no weights a server here can read")
    install = sorted(
        p
        for p in files
        if p in weights or (not p.endswith(WEIGHTS) and not NOT_INSTALLED.search(p))
    )
    architectures = config.get("architectures") or []
    return {
        **base,
        "format": "safetensors",
        "architectures": [str(a) for a in architectures if isinstance(a, str)],
        "model_type": str(config.get("model_type") or ""),
        "files": {p: files[p] for p in install},
        "bytes": sum(files[p] for p in install),
    }


def facts_on_disk(name, snapshot):
    """The facts of a model downloaded in ``snapshot`` (its folder in the
    Hugging Face cache)."""
    files = {}
    for top, _dirs, names in os.walk(snapshot):
        for f in names:
            path = os.path.join(top, f)
            try:
                files[os.path.relpath(path, snapshot)] = os.stat(path).st_size
            except OSError:
                continue

    def read_json(rel):
        try:
            with open(os.path.join(snapshot, rel), encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return None

    def read_prefix(rel, n):
        with open(os.path.join(snapshot, rel), "rb") as fh:
            return fh.read(n)

    return facts_from(name, files, read_json, read_prefix, os.path.basename(snapshot))


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_opener = urllib.request.build_opener(_NoRedirect)


def hub_open(url, token="", headers=None, timeout=20):
    """Open a Hub URL, following its redirects by hand: the token goes to
    the Hub only, never to the storage it sends the download to."""
    host = urllib.parse.urlsplit(url).netloc
    for _ in range(6):
        sent = dict(headers or {})
        if token and urllib.parse.urlsplit(url).netloc == host:
            sent["Authorization"] = f"Bearer {token}"
        try:
            return _opener.open(
                urllib.request.Request(url, headers=sent), timeout=timeout
            )
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303, 307, 308) and e.headers.get("Location"):
                url = urllib.parse.urljoin(url, e.headers["Location"])
                continue
            raise
    raise urllib.error.URLError("too many redirects")


def hub_listing(repo, revision="", token="", timeout=20):
    """(commit, {path: size}) of a repo on the Hub at ``revision`` (main by
    default)."""
    url = (
        f"{HUB}/api/models/{repo}/revision/"
        f"{urllib.parse.quote(revision or 'main', safe='')}?blobs=true"
    )
    with hub_open(url, token, timeout=timeout) as res:
        info = json.loads(res.read(32 * 2**20))
    files = {}
    for sibling in info.get("siblings") or []:
        if isinstance(sibling, dict) and sibling.get("rfilename"):
            size = sibling.get("size")
            files[sibling["rfilename"]] = size if isinstance(size, int) else 0
    return str(info.get("sha") or ""), files


def facts_on_hub(name, token="", timeout=20):
    """The facts of a model as the Hub has it now. Raises OSError (no
    Hub, no access: a gated model without a token) or LookupError."""
    repo, _quant, revision = split_name(name)
    commit, files = hub_listing(repo, revision, token, timeout)
    at = commit or revision or "main"

    def url(rel):
        return f"{HUB}/{repo}/resolve/{at}/{urllib.parse.quote(rel)}"

    def read_json(rel):
        try:
            with hub_open(url(rel), token, timeout=timeout) as res:
                return json.loads(res.read(64 * 2**20))
        except (urllib.error.HTTPError, ValueError):
            return None

    def read_prefix(rel, n):
        headers = {"Range": f"bytes=0-{n - 1}"}
        with hub_open(url(rel), token, headers, timeout=timeout) as res:
            return res.read(n)

    return facts_from(name, files, read_json, read_prefix, commit)


# -- runtimes ------------------------------------------------------------------


def load_runtimes(path, env=None):
    """(runtimes, rules) from runtimes.json at ``path``. An image named in
    the environment variable a runtime gives as ``env_image`` takes the
    place of the pinned one (the machine's admin says so)."""
    env = env or {}
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    runtimes = []
    for entry in data.get("runtimes") or []:
        runtime = dict(entry)
        override = env.get(runtime.get("env_image") or "")
        if override:
            runtime["image"] = override
        runtimes.append(runtime)
    return runtimes, list(data.get("rules") or [])


def _vllm_accepts(caps, facts, label):
    archs = facts.get("architectures") or []
    model_type = facts.get("model_type") or ""
    if any(a in set(caps.get("architectures") or ()) for a in archs):
        return True, ""
    # vLLM serves through transformers what transformers knows.
    if model_type and model_type in set(caps.get("model_types") or ()):
        return True, ""
    if not archs and not model_type:
        return None, "its config.json names no architecture"
    what = ", ".join(archs) or model_type
    return False, f"{label} does not know the architecture {what}"


def _llama_accepts(caps, facts, label):
    arch = facts.get("gguf_arch") or ""
    pre = facts.get("pre_tokenizer") or ""
    if not arch:
        return None, "its GGUF header names no architecture"
    if arch not in set(caps.get("architectures") or ()):
        return False, f"{label} does not know the architecture '{arch}'"
    known = caps.get("pre_tokenizers")
    if pre and known is not None and pre not in set(known):
        return False, f"{label} does not know the pre-tokenizer '{pre}'"
    return True, ""


#: How each family of runtimes tells whether it can serve a model.
ACCEPTS = {"vllm": _vllm_accepts, "llama": _llama_accepts}


def label_of(runtime):
    version = (runtime.get("capabilities") or {}).get("version")
    name = runtime.get("label") or runtime.get("name") or "?"
    return f"{name} {version}" if version else name


def accepts(runtime, facts):
    """(True, ""), (False, why not) or (None, why it cannot be told) for
    whether ``runtime`` can serve the model of ``facts``."""
    label = label_of(runtime)
    if facts.get("format") != runtime.get("serves"):
        return (
            False,
            f"{label} serves {runtime.get('serves')}, not {facts.get('format')}",
        )
    caps = runtime.get("capabilities")
    check = ACCEPTS.get(runtime.get("family"))
    if not caps or check is None:
        return None, f"what {label} can serve is not known yet"
    return check(caps, facts, label)


def choose(runtimes, facts):
    """(the runtime to serve the model with, "") or (None, why none can).
    The first that can; if none is known to, the first that might (its
    capabilities not read yet), so a machine that cannot tell still tries.
    Why none can names the runtimes of the model's format only."""
    maybe, why = None, []
    fitting = [r for r in runtimes if r.get("serves") == facts.get("format")]
    if not fitting:
        return None, f"no runtime here serves {facts.get('format') or 'it'}"
    for runtime in fitting:
        ok, reason = accepts(runtime, facts)
        if ok:
            return runtime, ""
        if ok is None and maybe is None:
            maybe = runtime
        if reason:
            why.append(reason)
    if maybe is not None:
        return maybe, ""
    return None, "; ".join(why)


def _listed(value):
    return value if isinstance(value, list) else [value]


def _holds(when, facts):
    for key, want in when.items():
        want = _listed(want)
        if key == "files":
            ok = all(f in set(facts.get("has") or ()) for f in want)
        elif key == "format":
            ok = facts.get("format") in want
        elif key == "model_type":
            ok = facts.get("model_type") in want
        elif key == "architecture":
            ok = (
                any(a in want for a in facts.get("architectures") or ())
                or facts.get("gguf_arch") in want
            )
        elif key == "pooling":
            ok = bool(facts.get("pooling")) in [bool(w) for w in want]
        elif key == "name_contains":
            ok = any(str(w).lower() in facts.get("name", "").lower() for w in want)
        else:
            # A condition this does not know never holds: a typo in the
            # rules does not apply one to every model.
            return False
        if not ok:
            return False
    return True


def extra_args(rules, runtime, facts):
    """The options the rules give a model on ``runtime``: each rule that
    names the runtime's family (or none) and whose ``when`` holds, in order,
    an option already given once not again."""
    out = []
    for rule in rules:
        family = rule.get("family")
        if family and family != runtime.get("family"):
            continue
        if not _holds(rule.get("when") or {}, facts):
            continue
        args = [str(a) for a in rule.get("args") or []]
        if args and not any(out[i : i + len(args)] == args for i in range(len(out))):
            out += args
    return out


# -- capabilities ----------------------------------------------------------------

#: What the agent runs in a vLLM image to learn what it serves: the
#: architectures of its model registry, the model types its transformers
#: knows (vLLM serves those through transformers) and the versions.
VLLM_PROBE = """
import json, logging
logging.disable(logging.CRITICAL)
from vllm import ModelRegistry
import vllm, transformers
from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
print(json.dumps({
    "version": vllm.__version__,
    "transformers": transformers.__version__,
    "architectures": sorted(ModelRegistry.get_supported_archs()),
    "model_types": sorted(CONFIG_MAPPING_NAMES),
}))
"""

LLAMA_SOURCES = "https://raw.githubusercontent.com/ggml-org/llama.cpp/{rev}/src/{file}"


def llama_capabilities(arch_cpp, vocab_cpp):
    """The architectures and pre-tokenizers a llama.cpp build knows, from
    its src/llama-arch.cpp and src/llama-vocab.cpp."""
    table = re.search(r"LLM_ARCH_NAMES\s*=\s*\{(.*?)\n\};", arch_cpp, re.S)
    archs = re.findall(
        r'\{\s*LLM_ARCH_\w+\s*,\s*"([^"]+)"\s*\}', table.group(1) if table else ""
    )
    pres = re.findall(r'tokenizer_pre\s*==\s*"([^"]+)"', vocab_cpp)
    if not archs or not pres:
        raise ValueError("llama.cpp's sources do not read as expected")
    return {
        "architectures": sorted(set(archs) - {"(unknown)"}),
        "pre_tokenizers": sorted(set(pres)),
    }
