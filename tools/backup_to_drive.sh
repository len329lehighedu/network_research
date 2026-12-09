#!/bin/sh
# Round-end backup of the repo to Google Drive (claude-research.md, round loop step 7).
#
# What it backs up, into ~/Documents/network_research_data_backup/<tag>/ and then the Drive folder:
#   data_delta_<tag>.tar.gz  every data file that is new or changed since the last backup (by content hash),
#                            from reinforcement_learning/data, game/data, network_sis/data, tracked by git or not
#   code_<tag>.tar.gz        the rest of the repo (code, reports, emails, figures, CLAUDE.md, claude-research.md,
#                            uncommitted edits); not .git, .venv, data folders, caches
#   manifest_<tag>.txt       "<git blob id>\t<path>" for EVERY data file on disk now (the full state, not the delta)
#   deleted_<tag>.txt        data paths in the last manifest that are gone now
#   archives_sha256_<tag>.tsv  name, files, bytes, sha256 of the two archives
# Restore: extract every backup's data archive in date order at the repo root (each holds only what changed),
# then compare with the newest manifest (DATA_BACKUP.md has the commands).
#
# Check, independent of tar: the data archive is extracted to a temp folder; its file set must equal the delta
# list and every file's `git hash-object` must equal the manifest's id. The script stops (exit 1) otherwise and
# copies nothing to Drive.
#
# Usage (repo root): sh tools/backup_to_drive.sh <tag, e.g. round14> [drive_dest_folder]
#   drive_dest_folder defaults to network_research_data_backup in the first Google Drive for desktop account
#   whose folder name ends in gmail.com; "none" = make and check the backup locally only.
set -eu; export LC_ALL=C
TAG=${1:?usage: sh tools/backup_to_drive.sh <tag> [drive_dest_folder|none]}
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
ROOT=${BACKUP_ROOT:-$HOME/Documents/network_research_data_backup}   # BACKUP_ROOT: for tests only
OUT=$ROOT/$TAG; TMP=$(mktemp -d "${TMPDIR:-/tmp}/backup_$TAG.XXXXXX")
DATA_DIRS="reinforcement_learning/data game/data network_sis/data"
[ -e "$OUT" ] && { echo "$OUT exists: pick a new tag (backups are never overwritten)"; exit 1; }

if [ "${2:-}" = none ]; then DEST=none
elif [ -n "${2:-}" ]; then DEST=$2
else
  acct=$(ls -d "$HOME"/Library/CloudStorage/GoogleDrive-*gmail.com 2>/dev/null | head -1)
  [ -n "$acct" ] || { echo "no gmail Google Drive folder in ~/Library/CloudStorage (add the account in the Google Drive app, or pass a folder / none)"; exit 1; }
  mydrive=$(ls -d "$acct"/*/ | grep -v -e "Shared drives" -e "chung" | head -1)   # 'My Drive' / 'Drive của tôi'
  DEST=${mydrive%/}/network_research_data_backup
fi
echo "start $(date '+%F %T') tag $TAG HEAD $(git rev-parse --short HEAD) dest $DEST"

# 1. Manifest of every data file on disk now.
find $DATA_DIRS -type f ! -name .DS_Store ! -name '*.pyc' ! -path '*/__pycache__/*' | sort > "$TMP/paths.txt"
git hash-object --no-filters --stdin-paths < "$TMP/paths.txt" | paste - "$TMP/paths.txt" > "$TMP/manifest.txt"

# 2. Last manifest (newest file; the 2026-12-08 one is `git ls-files -s` format: "mode id stage\tpath").
prev=$(ls -t "$ROOT"/*/manifest_*.txt 2>/dev/null | head -1 || true)   # by time: tag names need not sort by date
if [ -n "$prev" ]; then
  awk -F'\t' '{n = split($1, a, " "); print a[(n == 3) ? 2 : 1] "\t" $2}' "$prev" | sort -t "$(printf '\t')" -k2 > "$TMP/prev.txt"
else : > "$TMP/prev.txt"; fi
echo "last manifest: ${prev:-none}"

# 3. Delta = (id, path) pairs not in the last manifest; deleted = paths no longer on disk.
sort "$TMP/prev.txt" > "$TMP/prev_pairs.txt"; sort "$TMP/manifest.txt" > "$TMP/now_pairs.txt"
comm -13 "$TMP/prev_pairs.txt" "$TMP/now_pairs.txt" | cut -f2 | sort > "$TMP/delta.txt"
cut -f2 "$TMP/prev.txt" | sort > "$TMP/prev_paths.txt"
comm -23 "$TMP/prev_paths.txt" "$TMP/paths.txt" > "$TMP/deleted.txt"
echo "data files now $(wc -l < "$TMP/paths.txt" | tr -d ' '), new or changed $(wc -l < "$TMP/delta.txt" | tr -d ' '), deleted $(wc -l < "$TMP/deleted.txt" | tr -d ' ')"

mkdir -p "$OUT"
cp "$TMP/manifest.txt" "$OUT/manifest_$TAG.txt"; cp "$TMP/deleted.txt" "$OUT/deleted_$TAG.txt"

# 4. Pack the delta and check it.
if [ -s "$TMP/delta.txt" ]; then
  COPYFILE_DISABLE=1 tar --no-mac-metadata -czf "$OUT/data_delta_$TAG.tar.gz" -T "$TMP/delta.txt"
  mkdir "$TMP/x"; tar -xzf "$OUT/data_delta_$TAG.tar.gz" -C "$TMP/x"
  (cd "$TMP/x" && find . -type f | sed 's|^\./||' | sort > "$TMP/got.txt" \
     && git hash-object --no-filters --stdin-paths < "$TMP/got.txt" | paste - "$TMP/got.txt" | sort > "$TMP/got_pairs.txt")
  cmp -s "$TMP/delta.txt" "$TMP/got.txt" || { echo "CHECK FAILED: file set differs from the delta list"; exit 1; }
  bad=$(comm -23 "$TMP/got_pairs.txt" "$TMP/now_pairs.txt" | wc -l | tr -d ' ')
  [ "$bad" -eq 0 ] || { echo "CHECK FAILED: $bad files differ from the manifest"; exit 1; }
  echo "check ok: $(wc -l < "$TMP/got.txt" | tr -d ' ') files, every hash = manifest"
fi

# 5. Code archive (small; the files git does not hold are in it too).
COPYFILE_DISABLE=1 tar --no-mac-metadata --exclude ./.git --exclude ./.venv --exclude ./reinforcement_learning/data \
  --exclude ./game/data --exclude ./network_sis/data --exclude '__pycache__' --exclude .DS_Store \
  -czf "$OUT/code_$TAG.tar.gz" .
tar -tzf "$OUT/code_$TAG.tar.gz" > /dev/null

# 6. sha256 list.
for a in "$OUT"/*.tar.gz; do
  n=$(tar -tzf "$a" | grep -cv '/$' || true)
  printf "%s\t%s\t%s\t%s\n" "$(basename "$a")" "$n" "$(stat -f %z "$a")" "$(shasum -a 256 "$a" | cut -d' ' -f1)"
done | tee "$OUT/archives_sha256_$TAG.tsv"
rm -rf "$TMP"

# 7. Copy to the Drive folder (Google Drive for desktop uploads it), then compare byte sizes.
if [ "$DEST" != none ]; then
  mkdir -p "$DEST/$TAG"; cp "$OUT"/* "$DEST/$TAG"/
  for f in "$OUT"/*; do
    [ "$(stat -f %z "$f")" = "$(stat -f %z "$DEST/$TAG/$(basename "$f")")" ] || { echo "COPY SIZE MISMATCH $(basename "$f")"; exit 1; }
  done
  echo "copied to $DEST/$TAG; Drive uploads it in the background (check sizes on Drive with the connector)"
fi
echo "end $(date '+%F %T')"
