#!/bin/sh
# saetta installer. Downloads the release binary for Apple Silicon, checks its SHA-256
# and installs it into $SAETTA_PREFIX/bin (default ~/.local).
#   curl -fsSL https://saetta.dev/install.sh | sh
#   curl -fsSL https://saetta.dev/install.sh | sh -s -- --app    (also Saetta.app, the Mac app)
# --app (or SAETTA_APP=1) also installs Saetta.app into /Applications (~/Applications when that is
# not writable), checked against its SHA-256 like the binary.
# SAETTA_VERSION=0.8.1 pins a release (default: the latest). With saetta already installed by
# Homebrew it stops (brew upgrade saetta keeps one copy); SAETTA_FORCE=1 installs anyway.
set -eu
REPO=antonellof/saetta
ASSET=saetta-macos-arm64.tar.gz
PREFIX=${SAETTA_PREFIX:-$HOME/.local}
VERSION=${SAETTA_VERSION:-latest}
WANT_APP=${SAETTA_APP:-}
for a in "$@"; do case $a in --app) WANT_APP=1 ;; *) printf 'saetta: unknown option %s\n' "$a" >&2; exit 1 ;; esac; done

say() { printf 'saetta: %s\n' "$*"; }
die() { printf 'saetta: %s\n' "$*" >&2; exit 1; }

[ "$(uname -s)" = Darwin ] || die "macOS only (Apple Silicon)."
[ "$(uname -m)" = arm64 ] || die "Apple Silicon (arm64) only."
os=$(sw_vers -productVersion)
major=${os%%.*}; rest=${os#*.}; minor=${rest%%.*}
[ "$rest" = "$os" ] && minor=0
if [ "$major" -lt 26 ]; then
  die "needs macOS 26 or later (this is $os)."
fi
mem=$(( $(sysctl -n hw.memsize) / 1073741824 ))
if [ "$mem" -lt 32 ]; then
  say "warning: this Mac has $mem GB of memory; the smallest model (Qwen3.8-27B 4-bit) needs 32 GB."
elif [ "$mem" -lt 96 ]; then
  say "this Mac has $mem GB of memory: Qwen3.8-27B fits (saetta download picks it); Flash-Next needs 96 GB."
fi

# one copy: a Homebrew install is upgraded by Homebrew
if [ -z "${SAETTA_FORCE:-}" ] && command -v brew >/dev/null 2>&1 && brew list --formula saetta >/dev/null 2>&1; then
  die "saetta is installed with Homebrew: upgrade it with  brew upgrade saetta  (SAETTA_FORCE=1 installs a second copy)."
fi

if [ "$VERSION" = latest ]; then base="https://github.com/$REPO/releases/latest/download"
else base="https://github.com/$REPO/releases/download/v${VERSION#v}"; fi

tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
say "downloading $base/$ASSET"
curl -fsSL --connect-timeout 15 -o "$tmp/$ASSET" "$base/$ASSET" || die "download failed."
curl -fsSL --connect-timeout 15 -o "$tmp/$ASSET.sha256" "$base/$ASSET.sha256" || die "checksum download failed."
(cd "$tmp" && shasum -a 256 -c "$ASSET.sha256" >/dev/null) || die "checksum mismatch, not installed."
tar -xzf "$tmp/$ASSET" -C "$tmp"
src=$(find "$tmp" -maxdepth 1 -type d -name 'saetta-*' | head -1)
[ -x "$src/bin/saetta" ] || die "unexpected archive layout."

mkdir -p "$PREFIX/bin"
install -m 755 "$src/bin/saetta" "$PREFIX/bin/saetta"
say "installed $("$PREFIX/bin/saetta" version) into $PREFIX/bin"

# Saetta.app: the DMG's bundle copied into Applications (fetched with curl, so no quarantine)
if [ -n "$WANT_APP" ]; then
  say "downloading $base/Saetta.dmg"
  curl -fsSL --connect-timeout 15 -o "$tmp/Saetta.dmg" "$base/Saetta.dmg" || die "app download failed."
  curl -fsSL --connect-timeout 15 -o "$tmp/Saetta.dmg.sha256" "$base/Saetta.dmg.sha256" || die "app checksum download failed."
  (cd "$tmp" && shasum -a 256 -c Saetta.dmg.sha256 >/dev/null) || die "app checksum mismatch, not installed."
  apps=/Applications; [ -w "$apps" ] || { apps=$HOME/Applications; mkdir -p "$apps"; }
  mnt=$tmp/mnt; mkdir -p "$mnt"
  hdiutil attach -quiet -nobrowse -readonly -mountpoint "$mnt" "$tmp/Saetta.dmg" || die "could not open Saetta.dmg."
  pkill -x Saetta 2>/dev/null || true
  rm -rf "$apps/Saetta.app"
  ditto "$mnt/Saetta.app" "$apps/Saetta.app" || { hdiutil detach -quiet "$mnt"; die "could not copy Saetta.app into $apps."; }
  hdiutil detach -quiet "$mnt" || true
  say "installed Saetta.app into $apps (open it from Launchpad or: open -a Saetta)"
fi

case ":$PATH:" in *":$PREFIX/bin:"*) ;; *)
  say "add it to your PATH:  echo 'export PATH=\"$PREFIX/bin:\$PATH\"' >> ~/.zshrc && exec zsh" ;;
esac
# another saetta on the PATH: name it, and say when it runs instead of this one
first=$(command -v saetta 2>/dev/null || true)
for other in $(which -a saetta 2>/dev/null | sort -u); do
  [ "$other" = "$PREFIX/bin/saetta" ] && continue
  say "warning: another saetta is installed at $other ($("$other" version 2>/dev/null || echo unknown version)); remove it to keep one copy."
done
if [ -n "$first" ] && [ "$first" != "$PREFIX/bin/saetta" ]; then
  say "warning: \`saetta\` runs $first, which comes first in your PATH."
fi
cat <<'MSG'

Next:
  open -a Saetta                  # the Mac app, if you installed it (--app)
  saetta start code               # Saetta Code: the coding agent with the model inside it
  saetta                          # or pick a model and an agent (Claude Code, pi, opencode)
  saetta download                 # or by hand: the model that fits, into ~/Models (SAETTA_MODELS)
  saetta start claude             #   then: saetta start claude, pi or opencode
Docs: https://saetta.dev/docs
MSG
