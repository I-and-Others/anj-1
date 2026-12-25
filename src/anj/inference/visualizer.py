"""Rich terminal and HTML/notebook visualizers for WFC block diffusion collapse."""

from __future__ import annotations

import html
import time
from typing import Callable

from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.text import Text

from .wfc_solver import SolveResult, SolveStep


def _decode_piece(tok_id: int, mask_token_id: int, decode_fn: Callable[[list[int]], str]) -> str:
    if tok_id == mask_token_id:
        return "▢"
    piece = decode_fn([tok_id])
    return piece.replace("\n", "↵") if piece else f"[{tok_id}]"


def render_step_rich(
    step: SolveStep,
    mask_token_id: int,
    decode_fn: Callable[[list[int]], str],
    strategy: str = "",
) -> Panel:
    """Render a single WFC solve step as a color-coded Rich Panel.

    Color scheme:
    - Dim gray: ``<|mask|>`` positions
    - Green: newly collapsed tokens
    - Yellow: backtracked / re-masked positions
    """
    collapsed = set(step.collapsed_positions)
    backtracked = set(step.backtracked_positions)
    masked = set(step.masked_positions)

    txt = Text()
    for pos, tok_id in enumerate(step.tokens):
        piece = _decode_piece(tok_id, mask_token_id, decode_fn)
        if pos in backtracked:
            txt.append(f"[{piece}]", style="bold yellow")
        elif pos in collapsed:
            txt.append(piece, style="bold green")
        elif pos in masked or tok_id == mask_token_id:
            txt.append(" ▢ ", style="dim")
        else:
            txt.append(piece, style="white")

    title = (
        f"WFC {strategy} | block={step.block_idx} step={step.step_idx} | "
        f"masked={len(masked)} backtracked={len(backtracked)} H={step.mean_entropy:.2f}"
    )
    return Panel(txt, title=title, border_style="cyan")


def run_rich_live_demo(
    result: SolveResult,
    mask_token_id: int,
    decode_fn: Callable[[list[int]], str],
    delay: float = 0.03,
) -> None:
    """Animate a completed SolveResult in the terminal with Rich Live."""
    console = Console()
    with Live(console=console, refresh_per_second=30) as live:
        for step in result.steps:
            panel = render_step_rich(step, mask_token_id, decode_fn, strategy=result.strategy)
            live.update(panel)
            if delay > 0:
                time.sleep(delay)


def render_trace_html(
    result: SolveResult,
    mask_token_id: int,
    decode_fn: Callable[[list[int]], str],
    max_steps: int = 12,
) -> str:
    """Render selected WFC collapse steps as self-contained HTML for notebooks."""
    shown = result.steps[:max_steps]
    rows: list[str] = []
    for step in shown:
        collapsed = set(step.collapsed_positions)
        backtracked = set(step.backtracked_positions)
        masked = set(step.masked_positions)
        spans: list[str] = []
        for pos, tok_id in enumerate(step.tokens):
            piece = html.escape(_decode_piece(tok_id, mask_token_id, decode_fn))
            if pos in backtracked:
                spans.append(f'<span style="color:#d4a017;font-weight:bold;">[{piece}]</span>')
            elif pos in collapsed:
                spans.append(f'<span style="color:#2e8b57;font-weight:bold;">{piece}</span>')
            elif pos in masked or tok_id == mask_token_id:
                spans.append('<span style="color:#888;">▢</span>')
            else:
                spans.append(f"<span>{piece}</span>")
        rows.append(
            f'<div style="font-family:monospace;margin:4px 0;">'
            f'<b>B{step.block_idx}:S{step.step_idx:02d}</b> '
            f'<span style="color:#666;">(H={step.mean_entropy:.2f}, bt={len(backtracked)})</span> '
            + "".join(spans)
            + "</div>"
        )
    return (
        f'<div style="padding:10px;border:1px solid #444;border-radius:6px;">'
        f'<div><b>Strategy:</b> {html.escape(result.strategy)} | '
        f'<b>Steps:</b> {result.total_steps} | <b>Backtracks:</b> {result.total_backtracks}</div>'
        + "".join(rows)
        + "</div>"
    )
