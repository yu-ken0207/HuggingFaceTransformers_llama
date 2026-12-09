"""Run every curl example in README.md against a running LoRA service and compare with the JSON shown after it.

Start the service first (Docker or uvicorn), then:
    python check_readme_examples.py                          # service at http://127.0.0.1:8000
    python check_readme_examples.py http://127.0.0.1:8001    # service somewhere else
"""
import json
import pathlib
import re
import subprocess
import sys

README = pathlib.Path(__file__).resolve().parent / "README.md"
EXAMPLE = re.compile(r"```bash\n(curl -s http://127\.0\.0\.1:8000/(\w+).*?)\n```\n\n```json\n(.*?)\n```", re.S)


def main():
    api = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")
    examples = EXAMPLE.findall(README.read_text(encoding="utf-8"))
    matched = 0
    for command, endpoint, expected in examples:
        out = subprocess.run(["bash", "-c", command.replace("http://127.0.0.1:8000", api)],
                             capture_output=True, text=True).stdout
        try:
            same = json.loads(out) == json.loads(expected)
        except json.JSONDecodeError:
            same = False
        matched += same
        print(f"/{endpoint}: {'same as README' if same else 'DIFFERENT: ' + out.strip()}")
    print(f"{matched}/{len(examples)} README examples match")
    sys.exit(0 if examples and matched == len(examples) else 1)


if __name__ == "__main__":
    main()
