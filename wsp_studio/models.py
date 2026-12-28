"""Read-only discovery of project checkpoint pins. File presence is not verification."""
from hashlib import sha256
from pathlib import Path

PINS = {
    "pythia-70m":("a39f36b100fe8a5377810d56c3f4789b9c53ac42","model.safetensors",
                  "ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15",
                  "Subject · short CPU traces, reversible column swaps and GPT-NeoX tools"),
    "pythia-1.4b":("fedc38a16eea3bd36a96b906d78d11d2ce18ed79","model.safetensors",
                   "ad4388632e922d0c58c23cb315292d516deb70af0573f9c1543ce84158bff59c",
                   "Subject · tensor windows and GPT-NeoX tools"),
    "qwen2.5-1.5b":("8faed761d45a263340a0528343f099c05c9a4323","model.safetensors",
                    "a961db72e75d52b18e6b0c9d379e51a26973b233385e0e127fdda7d648aec796",
                    "Subject · tensor windows, Qwen2 tools and final-layer edits"),
    "qwen3.5-0.8b":("2fc06364715b967f1860aea9cf38778875588b17","model.safetensors-00001-of-00001.safetensors",
                    "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696",
                    "Subject · static tensor windows only"),
    "qwen3-8b-q5":("7c41481f57cb95916b40956ab2f0b139b296d974","Qwen3-8B-Q5_K_M.gguf",
                   "068bae163faa96ad48032daf4e071a6a28fe67d8dcc95367609c2ff165e52738",
                   "Editor · separate llama.cpp adapter only, no safetensors windows")
}


def local(repo=".", *, verify=False):
    """Inventory only known public model assets. Never starts a runtime or fetches a file."""
    root = Path(repo)
    entries = []
    for name,(rev,filename,expected,role) in PINS.items():
        if name == "pythia-70m":
            loc = Path.home()/".cache/huggingface/hub/models--EleutherAI--pythia-70m/snapshots"/rev
        elif name == "qwen3.5-0.8b":
            loc = root/".runs"/("qwen-"+rev)
        else:
            loc = root/".runs"/"weights"/rev
        path = loc/filename
        found = path.is_file()
        row = dict(model=name, revision=rev, use=role, file=str(path), expected_sha256=expected,
                   size=path.stat().st_size if found else None,
                   status="present, unverified" if found else "missing")
        if found and verify:
            digest = sha256()
            with path.open("rb") as src:
                while chunk := src.read(4*1024*1024):
                    digest.update(chunk)
            row["status"] = "verified" if digest.hexdigest() == expected else "mismatch"
        entries.append(row)
    return entries
