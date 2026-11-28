"""CLI: ``ingest`` writes the indices, ``ask`` and ``eval`` read them.

With no subcommand, load the artifacts once and answer questions in a loop.
Heavy imports stay inside the commands so ``--help`` does not load torch.
"""

import hashlib
import shutil
from dataclasses import dataclass
from pathlib import Path

import typer
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from repl_console.commands import CommandOutcome, LocalCommand

from multimodal_doc_qa.config import (
    ENV_PATH,
    Settings,
    abstract_paths,
    artifact_paths,
    documents_path,
    load_local_env,
)
from multimodal_doc_qa.graph import GraphDeps, build_graph, initial_state
from multimodal_doc_qa.limits import Budget
from multimodal_doc_qa.manifest import ManifestError, manifest_path, validate, write_manifest
from multimodal_doc_qa.retrievers.assembly import (
    ARMS,
    MODES,
    IndexNotFoundError,
    build_retriever,
)
from multimodal_doc_qa.schemas import (
    Answer,
    BBox,
    Citation,
    ImageDocument,
    PdfDocument,
    TextDocument,
    load_documents,
    page_id,
    save_documents,
)
from multimodal_doc_qa.ui import console as ui

app = typer.Typer(help="Agentic RAG over document images", add_completion=False)

_MODE_HELP = (
    "maxsim: late-interaction over page images. "
    "pool: one vector per page, the mean of those patches. "
    "ocr: page text embedded with the text encoder. "
    "abstract: a VLM description of each page, embedded as text. "
    "lexical: BM25 over the OCR chunks, no embeddings. "
    "lexical-kw: BM25 too, but an LLM extracts the query keywords first. "
    "hybrid-<dense>: RRF of the lexical arm with maxsim / pool / ocr / abstract. "
    "Set MDQ_MODE to change the default."
)

_IOU_THRESHOLD = 0.5


@dataclass(frozen=True)
class CitedMaterial:
    """One citation resolved to the files and OCR text that back it."""

    doc_id: str
    page: int
    pdf: Path | None
    txt: Path | None
    png: Path
    text: str | None
    bbox: BBox | None


def cited_materials(
    citations: list[Citation],
    artifacts: Path,
    page_texts: dict[tuple[str, int], str],
) -> list[CitedMaterial]:
    """Map each citation to its PDF, rendered page, and OCR text.

    The PDF is the ``<doc_id>.pdf`` sitting in ``artifacts``. Ingest does not copy it there.
    """
    render_dir = artifact_paths(artifacts)[0]
    materials: list[CitedMaterial] = []
    for citation in citations:
        materials.append(
            CitedMaterial(
                doc_id=citation.doc_id,
                page=citation.page,
                pdf=_artifact_file(artifacts, citation.doc_id, ".pdf"),
                txt=_artifact_file(artifacts, citation.doc_id, ".txt"),
                png=render_dir / citation.doc_id / f"p{citation.page:03d}.png",
                text=page_texts.get((citation.doc_id, citation.page)),
                bbox=citation.bbox,
            )
        )
    return materials


def _artifact_file(artifacts: Path, doc_id: str, suffix: str) -> Path | None:
    """``<doc_id><suffix>``, or the file whose name is already ``doc_id``.

    A shared stem makes the id the filename (``Test.pdf``). That file is not ``Test.pdf.pdf``.
    """
    candidate = artifacts / f"{doc_id}{suffix}"
    if candidate.is_file():
        return candidate
    named = artifacts / doc_id
    if named.is_file() and named.suffix.lower() == suffix:
        return named
    return None


def _ocr_page_texts(settings: Settings) -> dict[tuple[str, int], str]:
    """Page text from the OCR index, for display. Missing index means no text lines."""
    import torch

    _, _, ocr_path = artifact_paths(settings.artifacts_dir)
    if not ocr_path.is_file():
        return {}
    grouped: dict[tuple[str, int], list[str]] = {}
    for doc_id, payload in torch.load(ocr_path, weights_only=True).items():
        for text, page in payload["chunks"]:
            grouped.setdefault((doc_id, int(page)), []).append(text)
    return {key: "\n".join(parts) for key, parts in grouped.items()}


def _render_turn(
    answer: Answer | None,
    out: dict,
    budget: Budget,
    settings: Settings,
    artifacts: Path,
    page_texts: dict[tuple[str, int], str],
    *,
    question: str,
    mode: str,
) -> None:
    from multimodal_doc_qa.ui.viewer import append_turn

    if answer is None:
        ui.render_error(f"no answer (stop_reason={out['stop_reason']})")
    else:
        ui.render_reply(answer.text)
        ui.render_sources(cited_materials(answer.citations, artifacts, page_texts))
    append_turn(
        artifacts / "turns.jsonl",
        mode=mode,
        question=question,
        answer=answer,
        rounds=out["rounds"],
        calls=budget.calls,
        tokens=budget.tokens,
        stop_reason=out["stop_reason"],
    )
    ui.render_budget(
        rounds=out["rounds"],
        max_rounds=settings.max_rounds,
        calls=budget.calls,
        max_calls=settings.max_ask_calls,
        tokens=budget.tokens,
        max_tokens=settings.max_ask_tokens,
        elapsed=budget.elapsed(),
        max_seconds=settings.max_ask_seconds,
        stop_reason=out["stop_reason"],
    )


_INGEST_CORPUS = typer.Option(
    ..., "--corpus", help="Directory of PDF, image, .txt, or .md documents"
)
_INGEST_OUT = typer.Option(
    None, "--out", help="Artifacts directory (default: settings.artifacts_dir)"
)


@dataclass(frozen=True)
class IngestResult:
    """What one ingest changed. ``skipped`` are doc_ids already in the catalog."""

    added: list[str]
    skipped: list[str]
    documents: int
    index_mb: float
    elapsed_s: float


@app.command()
def ingest(
    corpus: Path = _INGEST_CORPUS,
    out: Path | None = _INGEST_OUT,
    append: bool = typer.Option(
        False, "--append", help="Keep what the catalog holds; encode only new doc_ids"
    ),
) -> None:
    """Persist both indices. One ``ask`` uses one; the ablation needs both.

    A PDF or a standalone image is encoded with ``encode_images``. Plain text is
    chunked and encoded with ``encode_texts``. Nothing rasterizes a text file.
    """
    try:
        run_ingest(corpus=corpus, out=out, append=append)
    except ManifestError as exc:
        ui.render_error(str(exc))
        raise typer.Exit(code=1) from exc


def run_ingest(
    corpus: Path,
    out: Path | None = None,
    *,
    append: bool = False,
    vision_encoder: object = None,
    ocr_embedder: object = None,
) -> IngestResult:
    """The body of ``ingest``, callable from the HTTP layer.

    ``append`` keeps what the catalog already holds and encodes only the doc_ids it does
    not. Encoders are passed in by a long-lived process so a second ingest does not load
    a second copy of a 500M checkpoint; ``None`` builds them here.
    """
    import time

    import torch

    from multimodal_doc_qa.embed.encoder import MultiVectorEncoder
    from multimodal_doc_qa.index.maxsim import MultiVectorIndex
    from multimodal_doc_qa.retrievers.text import OcrEmbedder

    started = time.monotonic()
    settings = Settings()
    artifacts = (out or settings.artifacts_dir).expanduser()
    render_dir, multivector_path, ocr_path = artifact_paths(artifacts)
    catalog = documents_path(artifacts)
    sources = _unique_files(_checked_sources(corpus.expanduser()))

    # Assign ids over the whole directory, then drop the ones already indexed: doing it
    # the other way round would change a shared stem's id from filename back to stem.
    existing = load_documents(catalog) if append and catalog.is_file() else {}
    pairs = _assign_doc_ids(sources)
    pending = [(source, doc_id) for source, doc_id in pairs if doc_id not in existing]
    skipped = [doc_id for _, doc_id in pairs if doc_id in existing]
    for doc_id in skipped:
        ui.echo(f"  skip {doc_id}: already indexed")
    documents: list[ImageDocument | PdfDocument | TextDocument] = list(existing.values())
    sources_by_id = {doc_id: source for source, doc_id in pairs}
    if append:
        # Before anything is appended: a vector from another checkpoint must not mix in.
        if multivector_path.is_file():
            validate(artifacts, settings, "visual")
        if ocr_path.is_file():
            validate(artifacts, settings, "text")
    if not pending:
        ui.echo(f"[yellow]nothing new[/] {artifacts}")
        if multivector_path.is_file():
            # Backfills the manifest for artifacts ingested before it existed. Reads the
            # index; never writes it.
            from multimodal_doc_qa.index.maxsim import MultiVectorIndex

            matrices = MultiVectorIndex.load(multivector_path).matrices()
            write_manifest(
                artifacts,
                settings,
                documents,
                matrices=matrices,
                ocr_docs=torch.load(ocr_path, weights_only=True) if ocr_path.is_file() else {},
                sources=sources_by_id,
            )
            ui.echo(f"manifest    {manifest_path(artifacts)}")
        return IngestResult(
            [], skipped, len(documents), _index_mb(multivector_path), time.monotonic() - started
        )

    artifacts.mkdir(parents=True, exist_ok=True)
    vision = (
        MultiVectorIndex.load(multivector_path)
        if append and multivector_path.is_file()
        else MultiVectorIndex(device="cpu")
    )
    ocr_docs: dict[str, dict] = (
        torch.load(ocr_path, weights_only=True) if append and ocr_path.is_file() else {}
    )
    vision_encoder = vision_encoder or MultiVectorEncoder(settings.embedder_model, settings)
    ocr_embedder = ocr_embedder or OcrEmbedder(settings.ocr_embedder_model, settings.device)
    ui.echo(
        f"vision encoder  {type(vision_encoder.model).__name__} {settings.embedder_model} "
        f"({settings.device}/{settings.dtype})"
    )
    ui.echo(f"ocr encoder     {settings.ocr_embedder_model} ({settings.device})")

    added: list[str] = []
    for source, doc_id in pending:
        document, payload = _index_source(
            source, doc_id, artifacts, render_dir, vision, vision_encoder, ocr_embedder
        )
        documents.append(document)
        ocr_docs[document.doc_id] = payload
        added.append(document.doc_id)

    vision.save(multivector_path)
    ocr_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ocr_docs, ocr_path)
    save_documents(documents, catalog)
    write_manifest(
        artifacts,
        settings,
        documents,
        matrices=vision.matrices(),
        ocr_docs=ocr_docs,
        sources=sources_by_id,
    )
    if settings.mode == "abstract" or settings.abstracts:
        _write_abstracts(settings, artifacts, render_dir, documents, ocr_embedder.encode)

    ui.echo(f"multivector {multivector_path}  ({vision.nbytes() / 1e6:.1f} MB)")
    ui.echo(f"ocr       {ocr_path}")
    ui.echo(f"[green]ingested[/] {len(added)} docs -> {artifacts}")
    return IngestResult(
        added, skipped, len(documents), _index_mb(multivector_path), time.monotonic() - started
    )


def _index_mb(path: Path) -> float:
    """On-disk index size; zero before the first ingest."""
    return path.stat().st_size / 1e6 if path.is_file() else 0.0


def remove_document(
    doc_id: str,
    out: Path | None = None,
    *,
    vision_encoder: object = None,
    ocr_embedder: object = None,
) -> list[str]:
    """Delete one document, then rebuild every index from what is left.

    Rebuilding re-encodes the remaining pages, which is slower than filtering the dicts
    but leaves no stale entry behind in any of the three indexes. It costs no model
    calls: the abstract cache is consulted per page, so only new bytes are described.

    Returns the doc_ids still indexed. ``KeyError`` for an unknown id, ``ValueError`` for
    one that would be read as a path.
    """
    if not doc_id or doc_id in {".", ".."} or "/" in doc_id or "\\" in doc_id:
        raise ValueError(f"bad doc_id {doc_id!r}")
    settings = Settings()
    artifacts = (out or settings.artifacts_dir).expanduser()
    render_dir, multivector_path, ocr_path = artifact_paths(artifacts)
    catalog = documents_path(artifacts)
    existing = load_documents(catalog) if catalog.is_file() else {}
    if doc_id not in existing:
        raise KeyError(doc_id)

    corpus = artifacts / "corpus"
    sources = _corpus_sources(corpus) if corpus.is_dir() else []
    doomed = [source for source, assigned in _assign_doc_ids(sources) if assigned == doc_id]
    if not doomed:
        # A corpus ingested from another directory has no source here, and rebuilding from
        # this one would silently drop every other document. Say so instead.
        raise ValueError(
            f"{doc_id} has no source in {corpus}; it was ingested from another directory"
        )

    # The cache is keyed by the sha256 of a PNG that is about to be deleted, so it has to
    # be pruned while those files still exist.
    _prune_abstract(doc_id, artifacts, render_dir)
    for source in doomed:
        source.unlink()
    shutil.rmtree(render_dir / doc_id, ignore_errors=True)
    if not Path(doc_id).suffix:
        (artifacts / f"{doc_id}.txt").unlink(missing_ok=True)

    ui.echo(f"[yellow]removed[/] {doc_id}")
    if not (_corpus_sources(corpus) if corpus.is_dir() else []):
        # No corpus left: drop the index files rather than saving empty ones, so the
        # available-arm list goes back to empty instead of offering arms with no pages.
        save_documents([], catalog)
        multivector_path.unlink(missing_ok=True)
        ocr_path.unlink(missing_ok=True)
        manifest_path(artifacts).unlink(missing_ok=True)
        ui.echo(f"[yellow]empty corpus[/] {artifacts}")
        return []

    run_ingest(
        corpus,
        artifacts,
        append=False,
        vision_encoder=vision_encoder,
        ocr_embedder=ocr_embedder,
    )
    return list(load_documents(catalog))


def _prune_abstract(doc_id: str, artifacts: Path, render_dir: Path) -> None:
    """Drop the document's pages from the abstract cache and its entry from the index."""
    import torch

    from multimodal_doc_qa.abstract import load_cache, save_cache

    cache_path, abstract_path = abstract_paths(artifacts)
    page_dir = render_dir / doc_id
    if page_dir.is_dir() and cache_path.is_file():
        cache = load_cache(cache_path)
        dropped = {
            hashlib.sha256(png.read_bytes()).hexdigest() for png in page_dir.glob("p*.png")
        }
        kept = {key: text for key, text in cache.items() if key not in dropped}
        if len(kept) != len(cache):
            save_cache(cache_path, kept)
    if abstract_path.is_file():
        payload = torch.load(abstract_path, weights_only=True)
        if payload.pop(doc_id, None) is not None:
            if payload:
                torch.save(payload, abstract_path)
            else:
                abstract_path.unlink()


def _write_abstracts(settings, artifacts, render_dir, documents, encode) -> None:
    """Bind one description to each page. The cache means a repeated ingest does not call the VLM again."""
    from multimodal_doc_qa.abstract import index_abstracts, load_cache

    cache_path, abstract_path = abstract_paths(artifacts)
    cache = load_cache(cache_path)
    payload = index_abstracts(
        documents, render_dir, encode, cache, cache_path, _page_describer(settings)
    )
    abstract_path.parent.mkdir(parents=True, exist_ok=True)
    import torch

    torch.save(payload, abstract_path)
    ui.echo(f"abstract   {abstract_path}  ({len(cache)} cached pages)")


def _page_describer(settings: Settings):
    """A ``png -> text`` callable. The chat model is loaded on the first uncached page."""
    model = None

    def describe(png: Path) -> str:
        nonlocal model
        if model is None:
            from multimodal_doc_qa.synth.answer import build_chat_model

            model = build_chat_model(settings)
        from multimodal_doc_qa.abstract import describe_page

        return describe_page(model, png)

    return describe


def _checked_sources(corpus: Path) -> list[Path]:
    """Every document in ``corpus``. A missing or empty directory stops ingest."""
    if not corpus.is_dir():
        ui.render_error(f"no such corpus directory: {corpus}")
        raise typer.Exit(code=1)
    sources = _corpus_sources(corpus)
    if not sources:
        ui.render_error(f"no documents in {corpus}")
        raise typer.Exit(code=1)
    return sources


def _assign_doc_ids(sources: list[Path]) -> list[tuple[Path, str]]:
    """Use the stem. A stem shared by two files becomes the filename, so both can be stored."""
    stems = [source.stem for source in sources]
    shared = {stem for stem in stems if stems.count(stem) > 1}
    return [(source, source.name if source.stem in shared else source.stem) for source in sources]


def _unique_files(sources: list[Path]) -> list[Path]:
    """Drop a later file whose bytes match an earlier one. The kept name is the first in sort order."""
    seen: dict[str, Path] = {}
    kept: list[Path] = []
    for source in sources:
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        previous = seen.get(digest)
        if previous is not None:
            ui.echo(f"  skip {source.name}: same bytes as {previous.name}")
            continue
        seen[digest] = source
        kept.append(source)
    return kept


def _index_source(source, doc_id, artifacts, render_dir, vision, vision_encoder, ocr_embedder):
    """Encode one file into the vision index and return its OCR payload."""
    from multimodal_doc_qa.baseline.ocr import chunk_texts

    document, page_texts = _ingest_source(source, doc_id, render_dir, vision, vision_encoder)
    chunks = chunk_texts(page_texts) or [("", 0)]
    # A shared stem makes doc_id the filename. Appending .txt would write Test.pdf.txt.
    if not Path(document.doc_id).suffix:
        sidecar = artifacts / f"{document.doc_id}.txt"
        if sidecar.resolve() != source.resolve():
            sidecar.write_text("\n\n".join(page_texts), encoding="utf-8")
    ui.echo(
        f"  {document.doc_id}: {document.origin} {len(page_texts)} pages, {len(chunks)} text chunks"
    )
    return document, {"index": ocr_embedder.encode([text for text, _ in chunks]), "chunks": chunks}


_TEXT_SUFFIXES = {".txt", ".md"}
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
_CORPUS_SUFFIXES = {".pdf", *_TEXT_SUFFIXES, *_IMAGE_SUFFIXES}


def _ingest_source(source, doc_id, render_dir, vision, vision_encoder):
    suffix = source.suffix.lower()
    if suffix == ".pdf":
        return _ingest_pdf(source, doc_id, render_dir, vision, vision_encoder)
    if suffix in _TEXT_SUFFIXES:
        return _ingest_text(source, doc_id, vision, vision_encoder)
    return _ingest_image(source, doc_id, render_dir, vision, vision_encoder)


def _ingest_text(source, doc_id, vision, vision_encoder):
    pages = _text_pages(source.read_text(encoding="utf-8"))
    if not pages:
        ui.render_error(f"{source.name} is empty")
        raise typer.Exit(code=1)
    for index, vectors in enumerate(vision_encoder.encode_texts(pages)):
        vision.add(page_id(doc_id, index), vectors)
    return TextDocument(doc_id=doc_id, pages=pages), pages


def _ingest_pdf(source, doc_id, render_dir, vision, vision_encoder):
    from PIL import Image

    from multimodal_doc_qa.baseline.ocr import extract_page_texts
    from multimodal_doc_qa.render.renderer import render_pages

    pages = render_pages(source, render_dir / doc_id)
    for page in pages:
        with Image.open(page) as image:
            vectors = vision_encoder.encode_images([image.convert("RGB")])[0]
        vision.add(page_id(doc_id, int(page.stem[1:])), vectors)
    return PdfDocument(doc_id=doc_id), extract_page_texts(source, pages)


def _ingest_image(source, doc_id, render_dir, vision, vision_encoder):
    from PIL import Image

    from multimodal_doc_qa.baseline.ocr import extract_image_text

    dest = render_dir / doc_id / "p000.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        rgb = image.convert("RGB")
        rgb.save(dest)
        vectors = vision_encoder.encode_images([rgb])[0]
        text = extract_image_text(rgb)
    vision.add(page_id(doc_id, 0), vectors)
    return ImageDocument(doc_id=doc_id), [text]


def _text_pages(raw: str) -> list[str]:
    """One retrieval page per chunk. The chunk index is the page number."""
    from multimodal_doc_qa.baseline.ocr import chunk_texts

    return [text for text, _ in chunk_texts([raw])]


def _corpus_sources(corpus: Path) -> list[Path]:
    """PDF, image, and plain-text documents in ``corpus``. Names sort so ingest order is stable."""
    return sorted(
        path
        for path in corpus.iterdir()
        if path.is_file() and path.suffix.lower() in _CORPUS_SUFFIXES
    )


def _resolve_mode(mode: str | None, settings: Settings) -> str:
    """CLI ``--mode`` wins. Otherwise ``MDQ_MODE`` (default ``maxsim``)."""
    chosen = mode or settings.mode
    if chosen not in MODES:
        raise typer.BadParameter(f"mode must be one of {', '.join(MODES)}, got {chosen!r}")
    return chosen


def _open_retriever(settings: Settings, mode: str):
    """Load one retrieval path, or stop the process when its index is missing."""
    try:
        return build_retriever(settings, mode)
    except (IndexNotFoundError, ManifestError) as exc:
        ui.render_error(str(exc))
        raise typer.Exit(code=1) from exc


def load_deps(
    settings: Settings, retriever: object, budget: Budget, *, enable_intent: bool = False
) -> GraphDeps:
    """Wire the graph's models. One chat model serves the three nodes and the answerer."""
    from multimodal_doc_qa.agent.nodes import Followups, Unsupported
    from multimodal_doc_qa.synth.answer import AnswerSynthesizer, build_chat_model

    chat = build_chat_model(settings)
    classifier = None
    if enable_intent:
        from intent import Category, Router

        # This hint is deliberately explicit: a short hint ("requires retrieving the
        # corpus") lets the model call a corpus question `chat` whenever it already
        # knows the answer, so the turn silently skips retrieval and answers ungrounded.
        # Measured 72/72 correct here vs 5/10 on a knowledge-answerable question.
        classifier = Router(
            chat,
            [
                Category(
                    "chat",
                    "a direct reply is the deliverable. Greetings, thanks, meta talk, and "
                    "also writing / explaining / translating / drafting / summarizing text, "
                    "or showing content that already exists. No retrieval or plan step is "
                    "needed",
                ),
                Category(
                    "work",
                    "the reply must be grounded in the document corpus, never in the "
                    "model's own knowledge. This includes every request to explain, "
                    "summarize, translate, compare, or state facts about the documents, "
                    "and anything answerable from them. Only pure greetings, thanks, and "
                    "questions about what the assistant can do are chat",
                ),
            ],
            fallback="work",
            guidance='A misclassified "chat" skips work that was needed.',
        )
    catalog = documents_path(settings.artifacts_dir)
    documents = load_documents(catalog) if catalog.is_file() else None
    render_dir = artifact_paths(settings.artifacts_dir)[0]
    rerank = None
    if settings.rerank:
        from multimodal_doc_qa.retrievers.rerank import PageRank, rerank_pages

        ranker = chat.with_structured_output(PageRank)

        async def rerank(query, docs, _ranker=ranker, _render=render_dir, _docs=documents):
            return await rerank_pages(_ranker, query, docs, _render, _docs)

    return GraphDeps(
        retriever=retriever,
        augment_model=chat,
        assessor_model=chat.with_structured_output(Followups),
        verifier_model=chat.with_structured_output(Unsupported),
        synth=AnswerSynthesizer(settings),
        render_dir=render_dir,
        documents=documents,
        budget=budget,
        rerank=rerank,
        classifier=classifier,
    )


@app.command()
def ask(
    question: str = typer.Argument(..., help="Question to answer from the ingested corpus"),
    mode: str | None = typer.Option(None, "--mode", help=_MODE_HELP),
) -> None:
    """Answer one question through the agentic graph."""
    settings = Settings()
    mode = _resolve_mode(mode, settings)

    retriever = _open_retriever(settings, mode)
    budget = Budget.from_settings(settings)
    deps = load_deps(settings, retriever, budget, enable_intent=True)

    with ui.working():
        out = build_graph(deps, settings).invoke(initial_state(question))
    answer = Answer.model_validate(out["answer"]) if out["answer"] else None
    _render_turn(
        answer,
        out,
        budget,
        settings,
        settings.artifacts_dir,
        _ocr_page_texts(settings),
        question=question,
        mode=mode,
    )
    if answer is None:
        raise typer.Exit(code=1)


_EVAL_QUESTIONS = typer.Option(
    ..., "--questions", help="Questions JSON: gold answer and evidence"
)
_EVAL_MODE = typer.Option(None, "--mode", help=_MODE_HELP)
_EVAL_OUT = typer.Option(None, "--out", help="results.jsonl to append to")


@app.command("eval")
def eval_questions(
    questions: Path = _EVAL_QUESTIONS,
    mode: str | None = _EVAL_MODE,
    out: Path | None = _EVAL_OUT,
    retrieval_only: bool = typer.Option(
        True,
        "--retrieval-only/--agentic",
        help="Retrieval only by default; --agentic adds the agent loop and answer generation",
    ),
    max_seconds: float | None = typer.Option(
        None, "--max-seconds", help="Stop the suite after this long and keep the rows so far"
    ),
    max_tokens: int | None = typer.Option(
        None, "--max-tokens", help="Stop the suite after this many tokens (--agentic only)"
    ),
) -> None:
    """Retrieval metrics by default. ``--agentic`` runs one graph per question.

    A reused graph would carry the previous ask's budget, so it is built per question.
    """
    from multimodal_doc_qa.eval.run import RESULTS_PATH, run_eval

    settings = Settings()
    mode = _resolve_mode(mode, settings)
    items = _load_questions(questions)
    retriever = _open_retriever(settings, mode)
    written = out or RESULTS_PATH
    # Only the keyword arm retrieves with an LLM, so only it records an extractor model.
    extractor_model = settings.answerer_model if ARMS[mode].needs_llm else None
    summary = run_eval(
        items,
        lambda question: (
            _eval_retrieval(question, retriever)
            if retrieval_only
            else _eval_one(question, settings, retriever)
        ),
        out_path=written,
        settings=settings,
        mode=mode,
        k=settings.top_k,
        iou_threshold=_IOU_THRESHOLD,
        max_tokens=max_tokens,
        max_seconds=max_seconds,
        retrieval_only=retrieval_only,
        extractor_model=extractor_model,
    )
    _print_eval(summary, settings, mode, _IOU_THRESHOLD, written, retrieval_only=retrieval_only)


def _load_questions(questions: Path):
    import json

    from multimodal_doc_qa.schemas import Question

    if not questions.is_file():
        ui.render_error(f"no questions at {questions}")
        raise typer.Exit(code=1)
    return [Question.model_validate(item) for item in json.loads(questions.read_text())]


def _ranked(retriever, question) -> list[str]:
    """One arm's page order, duplicates kept: that is what recall@k scores."""
    from multimodal_doc_qa.retrievers.contract import documents_to_hits

    return [hit.page_id for hit in documents_to_hits(list(retriever.invoke(question.text)))]


def _eval_retrieval(question, retriever):
    """One question's retriever-only outcome. No chat model and no graph are involved."""
    from multimodal_doc_qa.eval.run import QuestionRun

    return QuestionRun(
        answer=None,
        ranked=_ranked(retriever, question),
        pool=[],
        rounds=0,
        calls=0,
        tokens=0,
        stop_reason="",
    )


def _eval_one(question, settings: Settings, retriever):
    from multimodal_doc_qa.eval.run import QuestionRun

    budget = Budget.from_settings(settings)
    deps = load_deps(settings, retriever, budget)
    with ui.working():
        out_state = build_graph(deps, settings).invoke(initial_state(question.text))
    return QuestionRun(
        answer=Answer.model_validate(out_state["answer"]) if out_state["answer"] else None,
        ranked=_ranked(retriever, question),
        pool=out_state["page_ids"],
        rounds=out_state["rounds"],
        calls=budget.calls,
        tokens=budget.tokens,
        stop_reason=out_state["stop_reason"],
    )


def _print_eval(
    summary: dict,
    settings: Settings,
    mode: str,
    iou_threshold: float,
    written: Path,
    *,
    retrieval_only: bool,
) -> None:
    ui.echo(f"[bold]{mode}[/] over {summary['n_done']}/{summary['n_questions']} questions")
    if retrieval_only:
        ui.echo(
            f"nDCG@{settings.top_k} {summary['ndcg_at_k']:.4f}"
            f"  recall@{settings.top_k} {summary['recall_at_k']:.4f}"
        )
    else:
        ui.echo(
            f"nDCG@{settings.top_k} {summary['ndcg_at_k']:.4f}"
            f"  IoU@{iou_threshold:g} {summary['iou_at_threshold']:.4f}"
            f"  (strict containment {summary['bbox_hit_rate']:.4f})"
        )
        ui.echo(
            f"recall@{settings.top_k} {summary['recall_at_k']:.4f}"
            f"  pool {summary['pool_recall']:.4f}"
        )
    ui.echo(
        f"latency p50/p95 {summary['latency_p50_s']:.2f}s/{summary['latency_p95_s']:.2f}s"
        + (
            ""
            if retrieval_only
            else f"  tokens {summary['tokens']}  stop_reasons {summary['stop_reasons']}"
        )
    )
    if summary["stopped_after"]:
        ui.echo(f"[yellow]cut short before {summary['stopped_after']}[/]")
    ui.echo(f"written  {written}")


def _mode_models(settings: Settings, mode: str) -> str:
    return ui.mode_models(
        mode,
        embedder=settings.embedder_model,
        ocr=settings.ocr_embedder_model,
        describer=settings.answerer_model,
        extractor=settings.answerer_model,
    )


def _preload_retrievers(settings: Settings) -> tuple[dict[str, object], dict[str, str]]:
    """Load each encoder once, then every arm whose index is on disk.

    Shift-Tab only swaps the already-built retriever. A missing index is recorded
    and skipped; the models stay loaded.
    """
    from multimodal_doc_qa.embed.encoder import MultiVectorEncoder
    from multimodal_doc_qa.retrievers.text import OcrEmbedder

    encoder = MultiVectorEncoder(settings.embedder_model, settings)
    text_embedder = OcrEmbedder(settings.ocr_embedder_model, settings.device)
    loaded: dict[str, object] = {}
    missing: dict[str, str] = {}
    for name in MODES:
        try:
            loaded[name] = build_retriever(
                settings, name, encoder=encoder, text_embedder=text_embedder
            )
        except IndexNotFoundError as exc:
            missing[name] = str(exc)
    return loaded, missing


def _corpus_under_artifacts(artifacts: Path, arg: str) -> Path | None:
    """Resolve `arg` under `artifacts`. `.` is `artifacts` itself."""
    raw = Path(arg).expanduser()
    root = artifacts.expanduser().resolve()
    candidate = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
    if candidate != root and root not in candidate.parents:
        return None
    return candidate


class IndexCommand(LocalCommand):
    """Rebuild the artifacts index from a corpus directory and use it immediately."""

    name = "index"
    summary = "rebuild the index from a corpus under artifacts"

    def __init__(self, settings, artifacts, loaded, missing, page_texts, history, active) -> None:
        self._settings = settings
        self._artifacts = artifacts
        self._loaded = loaded
        self._missing = missing
        self._page_texts = page_texts
        self._history = history
        self._active = active

    def run(self, ctx, args: str) -> CommandOutcome:
        text = args.strip()
        if not text:
            return CommandOutcome(message="usage: /index <corpus-dir>")
        corpus = _corpus_under_artifacts(self._artifacts, text)
        if corpus is None:
            return CommandOutcome(message="path escapes artifacts")
        try:
            ingest(corpus=corpus, out=None)
        except typer.Exit:
            return CommandOutcome()
        new_loaded, new_missing = _preload_retrievers(self._settings)
        if not new_loaded:
            mode = self._active["mode"]
            ui.render_error(new_missing.get(mode) or next(iter(new_missing.values())))
            return CommandOutcome()
        self._loaded.clear()
        self._loaded.update(new_loaded)
        self._missing.clear()
        self._missing.update(new_missing)
        self._page_texts.clear()
        self._page_texts.update(_ocr_page_texts(self._settings))
        self._history.clear()
        mode = self._active["mode"]
        if mode not in self._loaded:
            mode = next(name for name in MODES if name in self._loaded)
            self._active["mode"] = mode
            return CommandOutcome(message=f"using the new index ({mode})")
        return CommandOutcome(message="using the new index")


def _repl(mode: str) -> None:
    """Load every retrieval arm up front, then answer questions until the user stops.

    A blank line is ignored. ``/quit`` exits. Ctrl-C during a turn cancels that turn only.
    Shift-Tab switches the retrieval path; the status bar names that path's models.
    Each question compiles its own graph. Earlier turns are messages, not a joined string.
    """
    from repl_console import Repl

    settings = Settings()
    artifacts = settings.artifacts_dir
    loaded, missing = _preload_retrievers(settings)
    if mode not in loaded:
        ui.render_error(missing[mode])
        raise typer.Exit(code=1)
    page_texts = _ocr_page_texts(settings)
    active = {"mode": mode}
    history: list[BaseMessage] = []

    try:
        from prompt_toolkit.key_binding import KeyBindings
    except ImportError:  # pragma: no cover - the dev env has prompt_toolkit
        bindings = None
    else:
        def switch(event) -> None:
            nxt = ui.other_mode(active["mode"])
            if nxt not in loaded:
                ui.render_error(missing[nxt])
                return
            active["mode"] = nxt
            event.app.invalidate()

        bindings = KeyBindings()
        bindings.add("s-tab")(switch)

    def on_task(message) -> None:
        question = str(message.content)
        _run_turn(
            settings,
            loaded[active["mode"]],
            question,
            history,
            artifacts,
            page_texts,
            active["mode"],
        )

    Repl(
        title="multimodal-doc-qa",
        info={
            "artifacts": str(artifacts),
            "mode": mode,
            "models": _mode_models(settings, mode),
        },
        root=Path.cwd(),
        extra_dirs=(artifacts,),
        commands=(
            IndexCommand(settings, artifacts, loaded, missing, page_texts, history, active),
        ),
        on_task=on_task,
        toolbar=lambda: ui.status_bar(active["mode"], _mode_models(settings, active["mode"])),
        key_bindings=bindings,
    ).run()


def _run_turn(
    settings, retriever, question: str, history: list[BaseMessage], artifacts, page_texts, mode: str
) -> None:
    """One ask. A failure is printed and the session stays up."""
    try:
        budget = Budget.from_settings(settings)
        deps = load_deps(settings, retriever, budget, enable_intent=True)
        with ui.working():
            out = build_graph(deps, settings).invoke(initial_state(question, history))
    except KeyboardInterrupt:
        ui.render_error("turn cancelled")
        return
    except Exception as exc:  # noqa: BLE001 - one bad turn must not end the session
        ui.render_error(str(exc))
        return

    answer = Answer.model_validate(out["answer"]) if out["answer"] else None
    _render_turn(
        answer, out, budget, settings, artifacts, page_texts, question=question, mode=mode
    )
    if answer is not None:
        history.extend([HumanMessage(content=question), AIMessage(content=answer.text)])


@app.command()
def chat(
    mode: str | None = typer.Option(None, "--mode", help=_MODE_HELP),
) -> None:
    """Load the artifacts once and answer questions until /quit, Ctrl-C, or Ctrl-D."""
    settings = Settings()
    _repl(_resolve_mode(mode, settings))


@app.callback(invoke_without_command=True)
def main(ctx: typer.Context) -> None:
    """Load ``local.env``, then start the REPL when no subcommand is given.

    The bare REPL takes its retrieval arm from ``MDQ_MODE``; ``chat --mode`` picks one
    per invocation. A ``--mode`` here would be accepted and silently ignored for every
    subcommand, which would make a mistyped arm look like the default one.
    """
    load_local_env(ENV_PATH)
    if ctx.invoked_subcommand is None:
        _repl(_resolve_mode(None, Settings()))


if __name__ == "__main__":
    app()
