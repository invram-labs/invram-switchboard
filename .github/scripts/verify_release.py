"""Verify a Switchboard draft locally or a published release in read-only CI."""

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import tarfile
import tomllib
import zipfile


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def api(endpoint, *args):
    repo = os.environ.get("GITHUB_REPOSITORY", "invram-labs/invram-switchboard")
    return subprocess.check_output(
        ["gh", "api", "--method", "GET", f"repos/{repo}{endpoint}", *args]
    )


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify(*, draft, release_id, commit, manifest_sha256, notes_sha256):
    require(re.fullmatch("[0-9a-f]{40}", commit), "Invalid approved commit")
    require(re.fullmatch("[0-9]+", release_id), "Invalid release ID")
    require(re.fullmatch("[0-9a-f]{64}", manifest_sha256), "Invalid manifest digest")
    require(re.fullmatch("[0-9a-f]{64}", notes_sha256), "Invalid release notes digest")
    if draft:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        require(head == commit, "Check out the approved commit before verifying a draft")

    # A post-publication check may run on a newer branch. Read only the approved
    # commit's blobs, never scripts or executable code from the downloaded archives.
    def source(name):
        return subprocess.check_output(["git", "show", f"{commit}:{name}"])

    version = tomllib.loads(source("Cargo.toml").decode())["workspace"]["package"]["version"]
    tag = "v" + version
    release = json.loads(api("/releases/" + release_id))
    require(release["draft"] is draft, "Unexpected release state")
    require(release["tag_name"] == tag and release["target_commitish"] == commit,
            "Release does not match approved version and commit")
    notes = release.get("body") or ""
    require(sha(notes.encode()) == notes_sha256, "Release notes differ from the approved text")
    require("Experimental — cross-compiled, untested on live Windows GPU hardware" in notes,
            "Missing Windows experimental warning")
    refs = json.loads(api("/git/matching-refs/tags/" + tag))
    targets = [r["object"]["sha"] for r in refs if r["ref"] == "refs/tags/" + tag]
    require(targets == [commit] or (draft and not targets), "Missing or mismatched release tag")

    names = {"LICENSE", "README.md", "SHA256SUMS.txt",
             f"invram-switchboard-{tag}-linux-x86_64.tar.gz",
             f"invram-switchboard-{tag}-win64-x86_64-experimental.zip"}
    assets = json.loads(api(f"/releases/{release_id}/assets?per_page=100"))
    require(len(assets) == len(names) and {a["name"] for a in assets} == names,
            "Unexpected release inventory")
    files = {}
    for asset in assets:
        require(asset["state"] == "uploaded", "Incomplete upload")
        data = api(f"/releases/assets/{asset['id']}", "-H", "Accept: application/octet-stream")
        require(asset["digest"] == "sha256:" + sha(data), "GitHub digest mismatch")
        files[asset["name"]] = data
    manifest = files.pop("SHA256SUMS.txt")
    require(sha(manifest) == manifest_sha256, "Manifest differs from the approved digest")
    lines = manifest.decode("ascii").splitlines()
    require(sorted(lines) == sorted(sha(data) + "  " + name for name, data in files.items()),
            "Asset checksum mismatch")
    notice = "THIRD-PARTY-NOTICES.txt"
    required = {name: source(name) for name in ("LICENSE", "README.md", notice)}
    for name in ("LICENSE", "README.md"):
        require(files[name] == required[name], "Source file mismatch for " + name)
    lock = sha(source("Cargo.lock"))
    require(("Cargo.lock SHA-256  " + lock).encode() in required[notice],
            "Dependency notices do not match Cargo.lock")
    for name, data in files.items():
        if name.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                require(len(z.namelist()) == len(set(z.namelist())), "Duplicate ZIP path")
                for member, expected_bytes in required.items():
                    require(member in z.namelist() and z.read(member) == expected_bytes,
                            name + " missing or mismatched " + member)
        elif name.endswith(".tar.gz"):
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as t:
                require(len(t.getnames()) == len(set(t.getnames())), "Duplicate tar path")
                for member, expected_bytes in required.items():
                    require(member in t.getnames() and t.getmember(member).isfile()
                            and t.extractfile(member).read() == expected_bytes,
                            name + " missing or mismatched " + member)
    print("Verified", "draft" if draft else "published release", release_id, tag, commit)
    if draft:
        print("Separate review and written authorization are required before manual publication.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["verify-draft", "verify-published"])
    parser.add_argument("--release-id", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--notes-sha256", required=True)
    args = parser.parse_args()
    verify(draft=args.mode == "verify-draft", release_id=args.release_id, commit=args.commit,
           manifest_sha256=args.manifest_sha256, notes_sha256=args.notes_sha256)
