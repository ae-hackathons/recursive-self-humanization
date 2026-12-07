#!/bin/bash
# Double-click in Finder to save an OpenRouter API key into .env as OPENROUTER_API_KEY (input is hidden).
# Other keys in .env are left untouched.
cd "$(dirname "$0")" || exit 1
echo "OpenRouter API key setup"
read -r -s -p "Paste the key and press Enter (nothing will show as you paste): " KEY
echo
KEY="$(printf '%s' "$KEY" | tr -d '[:space:]')"
if [ -z "$KEY" ]; then echo "No key entered, nothing saved."; exit 1; fi
umask 077
touch .env
grep -v '^OPENROUTER_API_KEY=' .env > .env.tmp || true
printf 'OPENROUTER_API_KEY=%s\n' "$KEY" >> .env.tmp
mv .env.tmp .env
chmod 600 .env
echo "Saved as OPENROUTER_API_KEY (ends ...${KEY: -4})."
echo "Checking the key with OpenRouter (free, no credits used)..."
RESP="$(curl -s -w '\nHTTP %{http_code}' https://openrouter.ai/api/v1/key -H "Authorization: Bearer $KEY")"
echo "$RESP" | sed 's/"key":"[^"]*"/"key":"(hidden)"/'
echo
echo "HTTP 200 above means the key works. You can close this window and tell Claude it's done."
