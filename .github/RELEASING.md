# Verify a Switchboard release

GitHub restricts [unpublished drafts](https://docs.github.com/en/rest/releases/releases#list-releases) to users with push access. The Actions workflow keeps read-only access. Neither verification path publishes or edits a release.

## Before publishing

Check out the approved commit. Use a maintainer account signed in to the GitHub CLI and Python 3.11 or newer. Take the full commit ID and both SHA-256 values from the independent approval record. The notes digest covers the exact UTF-8 release body, including line endings.

```sh
python3 .github/scripts/verify_release.py verify-draft \
  --release-id "$DRAFT_ID" --commit "$APPROVED_COMMIT" \
  --manifest-sha256 "$APPROVED_MANIFEST" --notes-sha256 "$APPROVED_NOTES"
```

The verifier checks the release state, target commit, tag, notes, five uploaded files, checksums and bundled notices. Stop on any mismatch. Obtain separate review and written approval before manually publishing the verified draft. Repeat verification if anything changes.

## After publishing

In **Actions → Check release → Run workflow**, select **verify-published**. Enter the same numeric release ID, commit and two digests. This check requires the live tag to point at the approved commit. It reads the source files from that commit even if the default branch has moved on.

The **build-only** option produces test archives for inspection. Their names and enclosing folders identify the Rust target. They cannot be uploaded as approved release downloads.

For a public draft, use the two separately reviewed, flat archives listed in the approved `SHA256SUMS.txt`. Each archive must contain both executables, `LICENSE`, `README.md` and `THIRD-PARTY-NOTICES.txt` at its root. Keep the `-experimental.zip` suffix on the Windows download. Upload the two archives, `LICENSE`, `README.md` and `SHA256SUMS.txt` unchanged.
