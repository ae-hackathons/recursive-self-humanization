#!/bin/bash
# Double-click in Finder to save a SECOND Pangram API key into .env as PANGRAM_API_KEY_2 (input is hidden).
# Your first key (PANGRAM_API_KEY) is left untouched.
cd "$(dirname "$0")" || exit 1
echo "Second Pangram API key setup"
read -r -s -p "Paste the second key and press Enter (nothing will show as you paste): " KEY
echo
KEY="$(printf '%s' "$KEY" | tr -d '[:space:]')"
if [ -z "$KEY" ]; then echo "No key entered, nothing saved."; exit 1; fi
umask 077
touch .env
grep -v '^PANGRAM_API_KEY_2=' .env > .env.tmp || true
printf 'PANGRAM_API_KEY_2=%s\n' "$KEY" >> .env.tmp
mv .env.tmp .env
chmod 600 .env
echo "Saved as PANGRAM_API_KEY_2 (ends ...${KEY: -4}). You can close this window and tell Claude it's done."
