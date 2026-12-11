from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ZB3D_ROOT = PROJECT_ROOT.parent
RUNTIME_DEPS = ZB3D_ROOT / "runtime_deps"
for candidate in (RUNTIME_DEPS, PROJECT_ROOT):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from zb3d_optsnd.c1_c6_pipeline import load_qwen_runtime  # noqa: E402
from zb3d_optsnd.e1_e9_pipeline import GroundedQASession  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Persistent ZB3D E6-E8 English chat")
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "e_module.yaml"
    )
    parser.add_argument("--run", type=Path, default=None)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--skip-qwen", action="store_true")
    parser.add_argument("--question", action="append", default=[])
    return parser.parse_args()


def parse_latest_run(path: Path) -> Path:
    values: Dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    run = Path(values.get("run", ""))
    if values.get("status") != "PASS" or not run.is_dir():
        raise RuntimeError(f"Invalid latest E pointer: {path}")
    return run


def json_ready(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    return value


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    output_root = Path(config["output_root"])
    run = args.run or parse_latest_run(output_root / "LATEST_SUCCESS.txt")
    final = json.loads((run / "E9" / "FINAL_OUTPUTS.json").read_text(encoding="utf-8"))
    evidence = json.loads((run / "E5" / "Evidence_JSON.json").read_text(encoding="utf-8"))
    c_run = Path(final["source_c_run"])
    hcls = np.load(c_run / "C2" / "c2_hidden_outputs.npz", allow_pickle=False)["hcls"].astype(
        np.float32, copy=False
    )
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    runtime = None
    if not args.skip_qwen:
        c_config = yaml.safe_load(Path(config["inputs"]["c_config"]).read_text(encoding="utf-8"))
        runtime = load_qwen_runtime(c_config, device)
    e6 = config["e6_qwen"]
    session = GroundedQASession(
        evidence=evidence,
        hcls=hcls,
        qwen_runtime=runtime,
        device=device,
        hcls_scale=float(e6["hcls_scale"]),
        max_history_turns=int(e6["max_history_turns"]),
        max_new_tokens=int(e6["max_new_tokens"]),
    )
    print(f"ZB3D chat ready: cloud={evidence['cloud_id']} device={device}")
    print("Ask English questions. Type exit to save the session and quit.")
    questions = list(args.question)
    interactive = not questions
    while True:
        if questions:
            question = questions.pop(0)
            print(f"You: {question}")
        elif interactive:
            try:
                question = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
        else:
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        turn = session.ask(question)
        print(f"ZB3D: {turn['answer']}")
        print(f"[{turn['grounding_status']}; focus_instance={turn['focus_instance_id']}]")
    session_dir = run / "E6_E8" / "interactive_sessions"
    session_dir.mkdir(parents=True, exist_ok=True)
    session_path = session_dir / f"session-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    session_path.write_text(
        json.dumps(
            json_ready(
                {
                    "cloud_id": evidence["cloud_id"],
                    "history_initial": [],
                    "history_final": session.history,
                    "history_contract": "Ht = H(t-1) + (Qt, At)",
                }
            ),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Session saved: {session_path}")


if __name__ == "__main__":
    main()

