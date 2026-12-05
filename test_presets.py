"""Standalone tests for prompt_enhancer/presets.py (preset resolution).

Pure logic, host-independent (stdlib only). Pins the auto-preset mapping:
the Forge-Neo UI preset maps to an LLM preset, and the FLUX checkpoint
override refines the base flux preset. Regression covered: the direct map
lookup used to return before the override branch could run, making
FLUX_CHECKPOINT_OVERRIDES dead and the krea override unreachable.

Run with the host venv's python:
    python test_presets.py
Exit code 0 on pass.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Resolve paths relative to this script's directory
_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

from prompt_enhancer.presets import resolve_auto_preset  # noqa: E402

passed = 0
failed = 0


def check(name: str, condition: bool, detail: str = ""):
    global passed, failed
    if condition:
        passed += 1
        print(f"  PASS: {name}")
    else:
        failed += 1
        print(f"  FAIL: {name}{(' - ' + detail) if detail else ''}")


def test_resolve_auto_preset():
    print("\n=== resolve_auto_preset ===")
    check("no forge preset -> None",
          resolve_auto_preset(forge_preset=None, checkpoint_name=None) is None)
    check("unmapped forge preset -> None",
          resolve_auto_preset(forge_preset="sd1", checkpoint_name="x") is None)
    check("zit -> z-image-turbo",
          resolve_auto_preset(forge_preset="zit", checkpoint_name="x") == "z-image-turbo")
    check("anima -> anima",
          resolve_auto_preset(forge_preset="anima", checkpoint_name="x") == "anima")
    check("flux without checkpoint -> flux-dev",
          resolve_auto_preset(forge_preset="flux", checkpoint_name=None) == "flux-dev")
    check("flux with non-krea checkpoint -> flux-dev",
          resolve_auto_preset(forge_preset="flux", checkpoint_name="sd_xl_base.safetensors") == "flux-dev")
    check("flux + krea checkpoint -> flux-krea-dev",
          resolve_auto_preset(forge_preset="flux", checkpoint_name="krea_realistic_v2.safetensors") == "flux-krea-dev")
    check("krea substring is case-insensitive",
          resolve_auto_preset(forge_preset="flux", checkpoint_name="KREA AI mix.safetensors") == "flux-krea-dev")
    check("forge preset casing is normalized",
          resolve_auto_preset(forge_preset="Flux", checkpoint_name="krea_thing.safetensors") == "flux-krea-dev")


def main():
    print("preset resolution tests (pure logic)")
    test_resolve_auto_preset()
    print(f"\n=== Results: {passed} passed, {failed} failed ===")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()