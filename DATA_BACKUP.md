# Data backups

Where the repo's data files are kept outside git, and how to restore and check them. One section per backup,
newest first.

## 2026-12-08 · commit `c1c67e7` (Rounds 7–13)

- **What:** every git-tracked file under `reinforcement_learning/data`, `game/data`, `network_sis/data` at
  `c1c67e7` ("report 13"): 9479 files, 14.1 GB raw, 2.2 GB in six `.tar.gz`. Paths inside the archives are
  repo-relative, so extracting at the repo root puts every file back in place.
- **Where:** Le Minh's personal Google Drive (the account the Google Drive connector uses), folder
  `network_research_data_backup/2026-12-08`
  ([link](https://drive.google.com/drive/folders/1nmS7Y7QpE3GFNv9WBigNSQFII6AXDEyY)). Local copy:
  `~/Documents/network_research_data_backup/2026-12-08/` (outside the repo).
- **Checked before upload (2026-12-08 22:38–22:40):** each archive extracted to a temp folder; its file set
  equals its pack list, and `git hash-object` of every extracted file equals the blob id in
  `manifest_git_blobs_2026-12-08.txt` (`git ls-files -s`): 9479 of 9479. A planted wrong id was caught.

| Archive (`network_research_data_<pack>_2026-12-08.tar.gz`) | Contents | Files | Raw MB | Packed MB | sha256 |
|---|---|---|---|---|---|
| `rl_community_loose` | loose files directly in `rl_community/` (Rounds 7–12) | 3784 | 4879 | 826 | `77e8359b…ec7f19` |
| `rl_community_uniform10` | `rl_community/uniform10/` (Round 13) | 1321 | 3949 | 589 | `f3070dd2…c677` |
| `rl_community_ring10` | `rl_community/ring10/` (Round 13) | 1310 | 3943 | 587 | `b8ebd59b…d901` |
| `rl_community_e3_diag` | `rl_community/e3_diag/` (Round 12) | 528 | 943 | 142 | `4431d829…62a5` |
| `rl_community_other_folders` | every other `rl_community/` subfolder (PPO runs, diagnostics) | 2348 | 342 | 69 | `6cbefbc3…492e` |
| `other_data` | `game/data`, `network_sis/data`, `reinforcement_learning/data` top level + `rollout_pilot` | 188 | 89 | 13 | `ef425f50…a5e5` |

Full sha256 values: `archives_sha256_2026-12-08.tsv` in the backup folder (columns: name, files, raw MB, packed MB,
sha256). The folder also holds `README.txt`, the manifest, and the scripts that made and checked the archives
(`make_backup.sh`, `pack_one.sh`, `verify_one.sh`).

Upload status: complete 2026-12-08. README, manifest, sha256 list and scripts uploaded by the agent; the six
archives uploaded by Le Minh (web). All 12 files are in the Drive folder with byte sizes equal to the local copies
(checked with the Drive connector).

<details><summary>Restore and verify</summary>

```sh
# in the folder holding the downloaded backup
shasum -a 256 -c <(awk -F'\t' '{print $5"  "$1}' archives_sha256_2026-12-08.tsv)
# from the repo root, per pack needed
tar -xzf /path/to/network_research_data_<pack>_2026-12-08.tar.gz
# check restored files against git's record (after extracting all packs)
cut -f2 /path/to/manifest_git_blobs_2026-12-08.txt > /tmp/paths.txt
git hash-object --no-filters --stdin-paths < /tmp/paths.txt | paste - /tmp/paths.txt > /tmp/got.txt
cut -f1 /path/to/manifest_git_blobs_2026-12-08.txt | awk '{print $2}' | paste - /tmp/paths.txt | diff - /tmp/got.txt && echo all match
```
</details>

Since 2026-12-08 these files are no longer in git (`.gitignore`; DECISIONS.md). Commit `c1c67e7` was rewritten as
`1c2751e` without them, so the manifest's blob ids are the only record of their content; they are still valid for
`git hash-object`.

## Next backups
At the end of each round: pack the new data folders the same way (`make_backup.sh` lists the packs), verify against
`git ls-files -s` (or a file list if the data is no longer in git), upload to a new dated folder, add a section here.
