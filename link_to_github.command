#!/bin/bash
# Double-click in Finder once: links this folder to github.com/ae-hackathons/recursive-self-humanization
# so you can git pull / push from here. Keeps your local files; .env stays git-ignored.
cd "$(dirname "$0")" || exit 1
REPO="https://github.com/ae-hackathons/recursive-self-humanization.git"
[ -d .git ] || git init -q -b main
git remote get-url origin >/dev/null 2>&1 || git remote add origin "$REPO"
git fetch -q origin && git reset -q origin/main && git branch -q --set-upstream-to=origin/main main
git status -s
echo "Linked to $REPO"
