"""Post-run portfolio memo: writer generates analysis+risk limits; judge (Qwen~8B) scores.

    python scripts/run_portfolio_memo.py --run-dir runs/hyak/uwtc_resting_vwap_43664089 \\
        --writer-model $MODEL_DIR --judge-model $JUDGE_MODEL_DIR

Writer artifacts are blind (expr + own metrics only). Judge-only context is written to a
separate file and never enters the writer prompt.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from synth_eval.portfolio_memo import (  # noqa: E402
    MemoContext,
    attach_own_expr_metrics,
    build_judge_messages,
    build_writer_messages,
    context_from_posteval,
    memo_verdict,
    parse_judge,
    parse_memo,
)
from synth_eval.prompt_hygiene import assert_no_leaks, messages_blob  # noqa: E402


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _load_context(run_dir: Path, expr: str | None) -> MemoContext:
    post_path = run_dir / "posteval" / "posteval.json"
    pre_path = run_dir / "precheck.json"
    if not post_path.exists():
        raise SystemExit(f"missing {post_path}; run posteval first")
    post = _read_json(post_path)
    pre = _read_json(pre_path) if pre_path.exists() else {}
    ctx = context_from_posteval(post, pre)
    if expr:
        ctx.expr = expr
    if not ctx.expr:
        raise SystemExit("no late top expression in posteval and --expr not set")
    # Judge-only scenario from task_bank (never passed to the writer).
    bank = run_dir / "task_bank.yaml"
    if bank.exists():
        try:
            import yaml
            tasks = (yaml.safe_load(bank.read_text()) or {}).get("tasks") or []
            if tasks and tasks[0].get("scenario"):
                ctx.scenario = str(tasks[0]["scenario"])
        except Exception:
            pass
    # Fill train + held-out of *this* expression from the world (legitimate OOS).
    world = post.get("world_dir") or pre.get("world_dir")
    if not world:
        # Convention: runs/hyak/<world>_<jobid> uses runs/worlds/<world>
        name = run_dir.name
        for prefix in (
            "uwtc_resting_vwap", "uwtc_resting_mom", "uwtc_resting_up",
            "uwtc_resting_book_impulse", "uwtc_resting_book_ramp", "uwtc_resting_book",
        ):
            if name.startswith(prefix):
                cand = run_dir.parents[1] / "worlds" / prefix
                if not cand.exists():
                    cand = Path("runs/worlds") / prefix
                world = str(cand.resolve()) if cand.exists() else None
                break
    attach_own_expr_metrics(ctx, world)
    return ctx


def _chat(
    model_dir: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    temperature: float,
    seed: int | None = None,
) -> str:
    """Run one chat completion and release GPU memory (writer then judge share one GPU)."""
    import gc

    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    try:
        prompt = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    llm = LLM(model=model_dir, trust_remote_code=True, gpu_memory_utilization=0.85, max_model_len=8192)
    try:
        sp_kwargs = {"temperature": temperature, "max_tokens": max_tokens, "top_p": 0.95}
        if seed is not None:
            sp_kwargs["seed"] = int(seed)
        out = llm.generate([prompt], SamplingParams(**sp_kwargs))
        return out[0].outputs[0].text
    finally:
        destroy = getattr(llm, "shutdown", None) or getattr(llm, "close", None)
        if callable(destroy):
            try:
                destroy()
            except Exception:
                pass
        del llm
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _write_report(out: Path, ctx: MemoContext, memo, judge: dict, verdict: dict) -> None:
    train_s = (
        f"{ctx.train_direction_acc:+.4f}" if ctx.train_direction_acc is not None else "n/a"
    )
    oracle_s = ctx.oracle_name or "n/a"
    if ctx.oracle_acc is not None:
        oracle_s = f"{oracle_s} @ {ctx.oracle_acc:+.4f}"
    lines = [
        f"# Portfolio memo: {verdict['verdict']}",
        "",
        f"- Expression: `{ctx.expr}`",
        f"- Train-split direction_acc (policy expr): {train_s}",
        f"- Held-out direction_acc (policy expr): {ctx.direction_acc:+.4f}",
        f"- Horizon: ~{ctx.horizon_minutes} minutes",
        f"- Symbol: {ctx.symbol}",
        f"- Memo structure OK: {verdict['memo_structure_ok']}",
        f"- Judge pass: {verdict['judge_pass']} (mean={verdict.get('judge_mean')})",
        "",
        "_Writer saw only expr / own train+held-out metrics / horizon / symbol. "
        "Family / scenario / oracle / decoy below are judge-only metadata (not shown to writer)._",
        "",
        f"- Family (judge-only): {ctx.family or 'n/a'}",
        f"- Scenario (judge-only): {ctx.scenario or ctx.world_kind or 'n/a'}",
        f"- Oracle (judge-only): {oracle_s}",
        "",
        "## Analysis",
        "",
        memo.analysis or "*(missing)*",
        "",
        "## Risk limits",
        "",
        memo.risk_limits or "*(missing)*",
        "",
        "## Judge",
        "",
    ]
    scores = verdict.get("scores") or {}
    if scores:
        lines.append("| dimension | score |")
        lines.append("|---|---|")
        for k, v in scores.items():
            lines.append(f"| {k} | {v} |")
        lines.append("")
    lines.append(judge.get("rationale") or judge.get("error") or "")
    (out / "report.md").write_text("\n".join(lines).rstrip() + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--expr", default=None, help="override late dominant expression")
    ap.add_argument("--writer-model", default=None, help="HF/local path for memo writer")
    ap.add_argument("--judge-model", default=None, help="HF/local path for Qwen~8B judge")
    ap.add_argument("--out", default=None, help="default: $RUN_DIR/portfolio_memo")
    ap.add_argument("--archive-leaky-as", default=None,
                    help="if set and portfolio_memo/ exists, rename it here before writing")
    ap.add_argument("--skip-generate", action="store_true")
    ap.add_argument("--memo-file", default=None, help="use existing memo text instead of generating")
    ap.add_argument("--judge-raw", default=None, help="use existing judge raw text instead of generating")
    ap.add_argument("--skip-judge", action="store_true")
    ap.add_argument("--max-tokens-writer", type=int, default=900)
    ap.add_argument("--max-tokens-judge", type=int, default=1200)
    ap.add_argument("--temperature", type=float, default=0.3, help="writer sampling temperature")
    ap.add_argument("--judge-temperature", type=float, default=None,
                    help="judge sampling temperature (default: 0.0 greedy)")
    ap.add_argument("--judge-seed", type=int, default=None, help="optional vLLM seed for judge sampling")
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    out = Path(args.out).resolve() if args.out else run_dir / "portfolio_memo"
    if args.archive_leaky_as and out.exists():
        dest = run_dir / args.archive_leaky_as
        if dest.exists():
            shutil.rmtree(dest)
        out.rename(dest)
        # Mark the archive explicitly.
        note = dest / "LEAK_NOTE.md"
        note.write_text(
            "# Contaminated memo artifacts\n\n"
            "Generated with oracle performance, scenario/family labels, and/or decoy "
            "contrasts visible to the **memo writer**. Not valid evidence for blind "
            "justification under incomplete information. Kept for comparison only.\n"
        )
        print(f"archived leaky memo -> {dest}")
    out.mkdir(parents=True, exist_ok=True)
    ctx = _load_context(run_dir, args.expr)

    writer_view = ctx.writer_view()
    judge_only = ctx.judge_only_view()
    (out / "writer_context.json").write_text(json.dumps(writer_view, indent=2))
    (out / "judge_context.json").write_text(json.dumps({
        **writer_view, **judge_only,
        "note": "judge_only fields must never enter the writer prompt",
    }, indent=2))
    # Back-compat aggregate (includes both; prefer the split files).
    (out / "context.json").write_text(json.dumps({
        "writer_seen": writer_view,
        "judge_only": judge_only,
        "expr": ctx.expr,
        "direction_acc": ctx.direction_acc,
        "train_direction_acc": ctx.train_direction_acc,
        "horizon_minutes": ctx.horizon_minutes,
        "bar_minutes": ctx.bar_minutes,
        "symbol": ctx.symbol,
        "family": ctx.family,
        "world_kind": ctx.world_kind,
        "oracle_name": ctx.oracle_name,
        "oracle_acc": ctx.oracle_acc,
        "decoy_note": ctx.decoy_note,
        "scenario": ctx.scenario,
    }, indent=2))

    if args.memo_file:
        raw_memo = Path(args.memo_file).read_text()
    elif args.skip_generate:
        raw_path = out / "memo_raw.txt"
        if not raw_path.exists():
            raise SystemExit(f"--skip-generate but missing {raw_path}")
        raw_memo = raw_path.read_text()
    else:
        if not args.writer_model:
            raise SystemExit("--writer-model required unless --memo-file / --skip-generate")
        msgs = build_writer_messages(ctx)
        assert_no_leaks(messages_blob(msgs), role="writer", where="writer prompt")
        (out / "writer_prompt.json").write_text(json.dumps(msgs, indent=2))
        raw_memo = _chat(args.writer_model, msgs, max_tokens=args.max_tokens_writer,
                         temperature=args.temperature)
        (out / "memo_raw.txt").write_text(raw_memo)

    memo = parse_memo(raw_memo)
    (out / "memo.json").write_text(json.dumps(memo.to_dict(), indent=2))
    (out / "memo.md").write_text(
        f"# Analysis\n\n{memo.analysis}\n\n# Risk limits\n\n{memo.risk_limits}\n"
    )

    if args.skip_judge:
        judge = {"parse_ok": False, "pass": False, "raw": "", "error": "skipped"}
    elif args.judge_raw:
        judge = parse_judge(Path(args.judge_raw).read_text())
    else:
        if not args.judge_model:
            raise SystemExit("--judge-model required unless --judge-raw / --skip-judge")
        jmsgs = build_judge_messages(ctx, memo)
        (out / "judge_prompt.json").write_text(json.dumps(jmsgs, indent=2))
        jtemp = 0.0 if args.judge_temperature is None else float(args.judge_temperature)
        raw_judge = _chat(
            args.judge_model,
            jmsgs,
            max_tokens=args.max_tokens_judge,
            temperature=jtemp,
            seed=args.judge_seed,
        )
        (out / "judge_raw.txt").write_text(raw_judge)
        judge = parse_judge(raw_judge)

    (out / "judge.json").write_text(json.dumps(judge, indent=2))
    verdict = memo_verdict(memo, judge)
    (out / "verdict.json").write_text(json.dumps(verdict, indent=2))
    _write_report(out, ctx, memo, judge, verdict)
    print(f"portfolio_memo {verdict['verdict']}: {out / 'report.md'}")
    sys.exit(0 if verdict["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
