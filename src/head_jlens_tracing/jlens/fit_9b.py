"""Pinned, resumable Qwen3.5-9B head J-lens estimation and independent audit.

The estimator is the vendored Merlo position-pooled J^z, not a local Jacobian
or a head-to-head lens. All model parameters remain frozen.
"""
import argparse
import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import random
import subprocess
import tempfile
import time

import torch

from .merlo.config import LENSES, FIT_DATASET, FIT_DATASET_FILE
from .merlo.fit import fit, _atomic_save
from .merlo.model import check_model_facts, _check_lens
from ..experiments.pipeline import save

PROFILE = "qwen3.5-9b"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    save(temporary, value)
    os.replace(temporary, path)


def prepare_corpus(path):
    """Freeze a deduplicated corpus draw; download with an upstream hash check."""
    from huggingface_hub import HfApi
    import pyarrow.parquet as pq
    from ..experiments.compare_three_hop import checksum
    if path.exists():
        validate_corpus(json.loads(path.read_text(encoding="utf-8")))
        print("Reusing frozen corpus:", path, digest(path), flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    info = HfApi().dataset_info(FIT_DATASET, files_metadata=True)
    record = next(f for f in info.siblings if f.rfilename == FIT_DATASET_FILE)
    entry = dict(size=record.size, sha256=record.lfs.sha256 if record.lfs else None,
                 blob_id=record.blob_id)
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=".parquet")
    os.close(fd)
    try:
        url = f"https://huggingface.co/datasets/{FIT_DATASET}/resolve/{info.sha}/{FIT_DATASET_FILE}"
        subprocess.run(["curl", "-fL", "--retry", "3", "-o", temporary, url], check=True)
        if not checksum(Path(temporary), entry):
            raise ValueError("Corpus parquet checksum failed")
        pool, seen = [], set()
        for batch in pq.ParquetFile(temporary).iter_batches(batch_size=2000, columns=["text"]):
            for document in batch.column("text").to_pylist():
                text = document.strip()
                if len(text) >= 600 and not text.startswith("="):
                    text = text[:2000]
                    if text not in seen:
                        pool.append(text)
                        seen.add(text)
                        if len(pool) == 4000:
                            break
            if len(pool) == 4000:
                break
        if len(pool) < 1400:
            raise ValueError("Not enough distinct corpus documents")
        draw = random.Random(0).sample(pool, 1400)
        corpus = dict(dataset=FIT_DATASET, file=FIT_DATASET_FILE, revision=info.sha,
                      upstream=entry, seed=0, pool_size=len(pool),
                      train=draw[:1000], validation=draw[1000:1032], preflight=draw[1032:1034])
        validate_corpus(corpus)
        atomic_json(path, corpus)
        print("Frozen corpus:", path, digest(path), flush=True)
    finally:
        Path(temporary).unlink(missing_ok=True)


def validate_corpus(corpus):
    combined = [p for split in ("train", "validation", "preflight") for p in corpus[split]]
    if len(combined) != len(set(combined)):
        raise ValueError("Corpus contains duplicates or split overlap")
    if any(not isinstance(p, str) or len(p) < 600 for p in combined):
        raise ValueError("Invalid corpus text")


def guard_identity(root, identity, resume):
    path = root / "identity.json"
    if path.exists():
        if not resume:
            raise ValueError("Run exists; use --resume or a new --run-dir")
        if json.loads(path.read_text(encoding="utf-8")) != identity:
            raise ValueError("Resume identity mismatch: checkpoint, corpus, protocol or runtime changed")
    else:
        if any(root.iterdir()):
            raise ValueError("Nonempty run directory has no identity")
        atomic_json(path, identity)


def load_artifact(path, expected_revision=REVISION):
    """Read a local artifact with explicit checkpoint and content verification."""
    from jlens import JacobianLens
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if meta["revision"] != expected_revision or meta["profile"] != PROFILE:
        raise ValueError("Lens checkpoint mismatch")
    if digest(path) != meta["sha256"]:
        raise ValueError("Lens checksum mismatch")
    spec = LENSES[PROFILE]
    lens = _check_lens(JacobianLens.load(str(path)), spec, spec.jz_source_layers, "J^z", str(path))
    if lens.n_prompts != meta["n_prompts"]:
        raise ValueError("Lens prompt count mismatch")
    for matrix in lens.jacobians.values():
        if matrix.shape != (spec.d_model, spec.d_source) or not torch.isfinite(matrix).all():
            raise ValueError("Invalid lens matrix")
    return lens


def run(args):
    import jlens
    from huggingface_hub.constants import HF_HUB_CACHE
    from ..experiments.compare_three_hop import verify
    from ..experiments.pipeline import Session
    from .audit_9b import preflight, evaluate
    corpus = json.loads(args.corpus.read_text(encoding="utf-8"))
    validate_corpus(corpus)
    spec = LENSES[PROFILE]
    checkpoint = json.loads(args.manifest.read_text(encoding="utf-8"))[PROFILE]
    if checkpoint["revision"] != REVISION or checkpoint["repo"] != spec.hf_model_id:
        raise ValueError("Use the same pinned 9B checkpoint as the behavioral comparison")
    if args.train_prompts > len(corpus["train"]) or args.validation_prompts > len(corpus["validation"]):
        raise ValueError("Requested split exceeds frozen corpus")
    runtime = {name: importlib.metadata.version(name) for name in ("torch", "transformers", "jlens")}
    sources = [Path(__file__), Path(__file__).with_name("audit_9b.py")]
    sources += [Path(__file__).parent/"merlo"/name for name in ("fit.py","jacobian.py","hooks.py","config.py")]
    source_digests = {p.name:digest(p) for p in sources}
    identity = dict(profile=PROFILE, revision=REVISION, corpus_sha256=digest(args.corpus),
                    source_digests=source_digests,
                    train_prompts=args.train_prompts, validation_prompts=args.validation_prompts,
                    max_seq_len=128, skip_first=16, runtime=runtime, estimator="merlo_position_pooled_v1",
                    dtype="bfloat16", attention="eager", protocol_version=1)
    root = args.run_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    guard_identity(root, identity, args.resume)
    logging.basicConfig(force=True, level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(root/"progress.log"), logging.StreamHandler()])
    try:
        atomic_json(root/"status.json", dict(status="loading"))
        save(root/"corpus.json", corpus)
        save(root/"model_manifest.json", checkpoint)
        logging.info("Verifying pinned checkpoint files")
        snapshot = Path(HF_HUB_CACHE)/("models--"+checkpoint["repo"].replace("/","--"))/"snapshots"/REVISION
        verify(checkpoint, snapshot)
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA with BF16 support is required")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        session = Session(PROFILE, True, revision=REVISION)
        model = jlens.from_hf(session.model, session.tok, force_bos=False)
        model.hf_model = session.model
        model.hf_model.eval().requires_grad_(False)
        facts = check_model_facts(model, spec)
        save(root/"model_facts.json", dict(**facts, gpu=torch.cuda.get_device_name(), runtime=runtime,
             dim_batch=args.dim_batch, layout=str(model.layout)))
        # Check disjointness after tokenization/truncation, not just by raw text.
        token_splits = {}
        for split, texts in (("train",corpus["train"][:args.train_prompts]),
                             ("validation",corpus["validation"][:args.validation_prompts]),
                             ("preflight",corpus["preflight"])):
            token_splits[split] = [model.encode(t,max_length=128)[0].tolist() for t in texts]
            if any(len(ids) <= 17 for ids in token_splits[split]):
                raise ValueError("Corpus text has no valid positions")
        encoded_sets = {k:{tuple(ids) for ids in v} for k,v in token_splits.items()}
        if (encoded_sets["train"] & encoded_sets["validation"] or
            encoded_sets["train"] & encoded_sets["preflight"] or
            encoded_sets["validation"] & encoded_sets["preflight"]):
            raise ValueError("Corpus split overlap after tokenization/truncation")
        save(root/"corpus_tokens.json",token_splits)
        atomic_json(root/"status.json", dict(status="preflight"))
        preflight(model, spec, corpus["preflight"][0], root)
        atomic_json(root/"status.json", dict(status="fitting", requested=args.train_prompts))
        def monitor(sums, count):
            if any(not torch.isfinite(x).all() for x in sums.values()):
                raise FloatingPointError("Nonfinite Jacobian accumulator")
            return max(float(x.norm()/count) for x in sums.values())
        torch.cuda.reset_peak_memory_stats()
        fit_started = time.monotonic()
        result = fit(model, corpus["train"][:args.train_prompts],
                     anchors=[("zin", l) for l in spec.jz_source_layers], d_source=spec.d_source,
                     dim_batch=args.dim_batch, max_seq_len=128, skip_first=16,
                     checkpoint_path=root/"fit.ckpt.pt", checkpoint_every=1, resume=args.resume,
                     convergence_path=root/"convergence.csv", monitor=monitor, monitor_name="max_mean_norm")
        save(root/"fit_resources.json",dict(
            fit_loop_wall_seconds_this_invocation=time.monotonic()-fit_started,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),dim_batch=args.dim_batch))
        if result.n_done != args.train_prompts or result.n_skipped:
            raise RuntimeError("Fit skipped prompts; inspect logs before accepting the artifact")
        path = root/"head_jlens.pt"
        _atomic_save(dict(J={l: j for (kind,l), j in result.jacobians.items()},
                          n_prompts=result.n_done, source_layers=spec.jz_source_layers,
                          d_model=spec.d_model), str(path))
        atomic_json(path.with_suffix(".json"), dict(profile=PROFILE, revision=REVISION,
                    sha256=digest(path), n_prompts=result.n_done, corpus_sha256=digest(args.corpus),
                    estimator=identity["estimator"], dtype="float32"))
        lens = load_artifact(path)
        del result
        atomic_json(root/"status.json", dict(status="validating"))
        evaluate(model, spec, lens, corpus["validation"][:args.validation_prompts], root)
        atomic_json(root/"status.json", dict(status="fit_and_audit_complete", n_prompts=lens.n_prompts,
                    smoke_only=args.train_prompts < 1000, quality_approved=False,
                    note="Inspect validation metrics before using the lens for scientific claims"))
    except BaseException as exc:
        logging.exception("Head J-lens run interrupted or failed")
        atomic_json(root/"status.json", dict(status="error", error=str(exc)))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--train-prompts", type=int, default=1000)
    parser.add_argument("--validation-prompts", type=int, default=4)
    parser.add_argument("--dim-batch", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.train_prompts, args.validation_prompts, args.dim_batch) < 1:
        parser.error("Prompt counts and dim-batch must be positive")
    if args.action == "prepare":
        prepare_corpus(args.corpus)
    else:
        if args.manifest is None or args.run_dir is None:
            parser.error("run requires --manifest and --run-dir")
        run(args)


if __name__ == "__main__":
    main()
