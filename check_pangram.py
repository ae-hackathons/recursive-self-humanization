"""Check that the Pangram API key in .env works.

Usage:
    python check_pangram.py              # balance check + one short detection call
    python check_pangram.py --no-predict # balance check only (spends no credits)
    python check_pangram.py --key2       # use PANGRAM_API_KEY_2 instead
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from pangram import Pangram

SAMPLE = (
    "Recursive self-improvement raises a hard question for alignment: if a model "
    "helps train its successor, which of its values survive the handoff, and how "
    "would we notice if one quietly drifted? This short paragraph is just a test "
    "input to confirm the Pangram API responds."
)


def main() -> int:
    load_dotenv(Path(__file__).parent / ".env")
    var = "PANGRAM_API_KEY_2" if "--key2" in sys.argv else "PANGRAM_API_KEY"
    key = os.getenv(var, "").strip()
    if not key:
        print(f"{var} is empty. Add it to .env (double-click the add_*_key.command script).")
        return 1
    print(f"Using {var}")
    print(f"Key loaded (ends ...{key[-4:]}, {len(key)} chars)")

    client = Pangram(api_key=key)

    try:
        bal = client.get_balance()
    except Exception as e:  # noqa: BLE001
        print(f"Balance check FAILED: {e}")
        return 1
    print("Auth OK. Balance (USD):", {k: v for k, v in bal.items()})

    if "--no-predict" in sys.argv:
        return 0

    try:
        models = client.list_models()
        print("Models available:", models)
    except Exception as e:  # noqa: BLE001
        print(f"(list_models failed, continuing: {e})")

    try:
        r = client.predict(SAMPLE, model="default", timeout=120)
    except Exception as e:  # noqa: BLE001
        print(f"Detection call FAILED: {e}")
        return 1
    print(
        f"Detection OK. model v{r.get('version')} -> {r.get('prediction_short')} | "
        f"AI {r.get('fraction_ai'):.2f} / assisted {r.get('fraction_ai_assisted'):.2f} / "
        f"human {r.get('fraction_human'):.2f}"
    )
    print("Headline:", r.get("headline"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
