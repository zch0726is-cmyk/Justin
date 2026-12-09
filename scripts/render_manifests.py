"""Fill the Homebrew formula and Scoop manifest templates for a release.

usage: python scripts/render_manifests.py VERSION REPO DIST_DIR OUT_DIR
DIST_DIR holds envman-macos-arm64.tar.gz, envman-macos-x86_64.tar.gz, envman-windows-x64.zip.
"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS = {"sha_macos_arm64": "envman-macos-arm64.tar.gz",
          "sha_macos_x86_64": "envman-macos-x86_64.tar.gz",
          "sha_windows_x64": "envman-windows-x64.zip"}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def render(template: Path, values: dict) -> str:
    text = template.read_text(encoding="utf-8")
    for k, v in values.items():
        text = text.replace("{" + k + "}", v)
    return text


def main(version: str, repo: str, dist: str, out: str) -> None:
    values = {"version": version.lstrip("v"), "repo": repo}
    values |= {k: sha256(Path(dist) / name) for k, name in ASSETS.items()}
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "envman.rb").write_text(render(ROOT / "packaging/homebrew/envman.rb.tmpl", values), encoding="utf-8")
    (out_dir / "envman.json").write_text(render(ROOT / "packaging/scoop/envman.json.tmpl", values), encoding="utf-8")
    print(f"rendered envman.rb and envman.json for {values['version']} into {out_dir}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
