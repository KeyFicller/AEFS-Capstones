"""Unified CLI entry point (`drunken-gpt`) for server, browser lab, evaluation, and diagrams."""

from __future__ import annotations

import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from .config import DRINK_PROFILES
from .engine import DrunkenEngine, discover_local_models
from .evaluate import FIVE_PAIR_PROMPT, run_drink_sweep
from .viz import write_flow
from .web.server import serve as serve_pytorch_lab

app = typer.Typer(
    name="drunken-gpt",
    help="White-box Transformer perturbation lab (PyTorch & WebGPU).",
    no_args_is_help=True,
)
console = Console()


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


@app.command("serve")
def cmd_serve(
    host: Annotated[
        str,
        typer.Option(help="Bind host for the FastAPI PyTorch lab."),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option(help="Bind port for the FastAPI PyTorch lab."),
    ] = 8765,
) -> None:
    """Start the interactive PyTorch FastAPI Web Lab."""
    console.print(f"[bold cyan]Starting DrunkenGPT PyTorch Lab[/bold cyan] at http://{host}:{port}")
    serve_pytorch_lab(host=host, port=port)


@app.command("browser")
def cmd_browser(
    host: Annotated[
        str,
        typer.Option(help="Bind host for the static WebGPU/WASM browser lab."),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option(help="Bind port for the static WebGPU/WASM browser lab."),
    ] = 8766,
    directory: Annotated[
        Path | None,
        typer.Option(help="Static directory to serve (defaults to projects/drunken-gpt/browser)."),
    ] = None,
) -> None:
    """Serve the client-side WebGPU/WASM browser lab."""
    target_dir = directory or (_project_root() / "browser")
    if not target_dir.is_dir():
        raise typer.BadParameter(f"Browser lab directory not found: {target_dir}")
    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(target_dir))
    with ThreadingHTTPServer((host, port), handler) as httpd:
        console.print(
            f"[bold cyan]Serving DrunkenGPT Browser Lab[/bold cyan] ({target_dir}) at http://{host}:{port}"
        )
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            console.print("\n[yellow]Stopped browser lab server.[/yellow]")


@app.command("models")
def cmd_models() -> None:
    """List locally cached Hugging Face CausalLM checkpoints available offline."""
    models = discover_local_models()
    if not models:
        console.print("[yellow]No locally cached CausalLM checkpoints found in HF cache.[/yellow]")
        return
    table = Table(title="Locally Cached CausalLM Models")
    table.add_column("Model ID", style="cyan")
    table.add_column("Architecture")
    table.add_column("Layers", justify="right")
    table.add_column("Q / KV Heads", justify="right")
    table.add_column("Hidden", justify="right")
    table.add_column("Chat")
    for info in models:
        table.add_row(
            info.model_id,
            info.architecture,
            str(info.num_layers),
            f"{info.num_heads} / {info.num_kv_heads}",
            str(info.hidden_size),
            "yes" if info.has_chat_template else "no",
        )
    console.print(table)


@app.command("eval")
def cmd_eval(
    model: Annotated[
        str | None,
        typer.Option(
            help="Local HF model ID (defaults to Qwen/Qwen2.5-0.5B-Instruct or first cached model)."
        ),
    ] = None,
    profiles: Annotated[
        str,
        typer.Option(help="Comma-separated drink profile IDs to sweep across 0..5 drinks."),
    ] = "attn_sparse_mid,attn_no_sink,attn_blur,rope,layer_skip,kv_cache",
    seed: Annotated[int, typer.Option(help="Deterministic random seed.")] = 42,
    max_new_tokens: Annotated[int, typer.Option(help="Maximum new tokens per trial.")] = 80,
    device: Annotated[
        str | None,
        typer.Option(help="Explicit device override (cpu, mps, cuda)."),
    ] = None,
    dtype: Annotated[
        str | None,
        typer.Option(help="Explicit dtype override (fp32, fp16, bf16)."),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option(
            help="Output JSONL path (defaults to projects/drunken-gpt/eval/results.jsonl)."
        ),
    ] = None,
) -> None:
    """Run deterministic 0..5 drink ablation on the five-pair recall task."""
    profile_list = [p.strip() for p in profiles.split(",") if p.strip()]
    unknown = [p for p in profile_list if p not in DRINK_PROFILES]
    if unknown:
        raise typer.BadParameter(f"Unknown profiles {unknown}; valid: {sorted(DRINK_PROFILES)}")

    target_model = model
    if target_model is None:
        cached = discover_local_models()
        ids = [m.model_id for m in cached]
        if "Qwen/Qwen2.5-0.5B-Instruct" in ids:
            target_model = "Qwen/Qwen2.5-0.5B-Instruct"
        elif cached:
            target_model = cached[0].model_id
        else:
            target_model = "Qwen/Qwen2.5-0.5B-Instruct"

    out_path = out or (_project_root() / "eval" / "results.jsonl")
    console.print(f"[bold cyan]Loading[/bold cyan] {target_model}...")
    engine = DrunkenEngine(model_id=target_model, device=device, dtype=dtype)
    records = run_drink_sweep(
        engine=engine,
        profiles=profile_list,
        out_path=out_path,
        prompt=FIVE_PAIR_PROMPT,
        seed=seed,
        max_new_tokens=max_new_tokens,
    )

    table = Table(title=f"Five-Pair Copy Challenge ({target_model}, seed={seed})")
    table.add_column("Profile", style="cyan")
    for lvl in range(6):
        table.add_column(f"{lvl} drinks", justify="center")
    by_prof: dict[str, dict[int, str]] = {}
    for rec in records:
        by_prof.setdefault(rec.profile_id, {})[rec.drink_level] = (
            f"{rec.pairs_matched}/{rec.pairs_total}"
        )
    for prof in profile_list:
        row = [prof, *[by_prof[prof].get(lvl, "-") for lvl in range(6)]]
        table.add_row(*row)
    console.print(table)
    console.print(f"[green]Wrote {len(records)} records to[/green] {out_path}")


@app.command("flow")
def cmd_flow(
    out: Annotated[
        Path | None,
        typer.Option(help="Output diagram path (defaults to projects/drunken-gpt/graph.png)."),
    ] = None,
) -> None:
    """Generate the white-box perturbation architecture diagram (`graph.png`)."""
    dest = write_flow(out or (_project_root() / "graph.png"))
    console.print(f"[green]Wrote diagram to[/green] {dest}")


def main() -> None:
    """Console script entry point."""
    app()


if __name__ == "__main__":
    main()
