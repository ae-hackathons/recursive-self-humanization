#!/bin/bash
# Double-click in Finder to save your Pangram API key into .env (input is hidden).
cd "$(dirname "$0")"
echo "Pangram API key setup"
read -r -s -p "Paste your key and press Enter (nothing will show as you paste): " KEY
echo
KEY="$(printf '%s' "$KEY" | tr -d '[:space:]')"
if [ -z "$KEY" ]; then echo "No key entered, nothing saved."; exit 1; fi
umask 077
printf 'PANGRAM_API_KEY=%s\n' "$KEY" > .env
echo "Saved to .env (ends ...${KEY: -4}). You can close this window and tell Claude it's done."
