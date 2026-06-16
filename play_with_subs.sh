#!/usr/bin/env bash
# play_with_subs.sh — preview a video with the generated ASS overlay, rendered live.
# Subtitles (including \pos overlay text) are drawn by libass; no re-encoding.
set -euo pipefail
VIDEO="${1:?usage: play_with_subs.sh <video> <ass>}"
ASS="${2:?usage: play_with_subs.sh <video> <ass>}"
# Recommended: mpv has the most faithful libass \pos/overlay positioning.
mpv "$VIDEO" --sub-file="$ASS"
# --- alternatives (comment mpv above, uncomment one) ---
# VLC:
# vlc "$VIDEO" --sub-file "$ASS"
# ffplay:
# ffplay -vf "ass=$ASS" "$VIDEO"
