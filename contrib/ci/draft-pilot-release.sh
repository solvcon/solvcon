#!/bin/bash
set -euo pipefail

cd dist
name="pilot-$TAG-macos-arm64.dmg"
checksum=$(sha256sum pilot.dmg)
[[ "$checksum" == "$VERIFIED_SHA256  pilot.dmg" ]]

releases=$(gh api --paginate --slurp "repos/$GITHUB_REPOSITORY/releases")
existing=$(jq -c --arg tag "$TAG" 'first(.[][] | select(.tag_name == $tag)) // empty' <<< "$releases")
if [[ -n "$existing" ]]; then
    url=$(jq -r .html_url <<< "$existing")
    printf 'Existing release left unchanged: %s\n' "$url" >> "$GITHUB_STEP_SUMMARY"
    if ! jq -e --arg dmg "$name" '
        [.assets[] | select(.state == "uploaded" and .size > 0) | .name]
        | any(. == $dmg)' \
        <<< "$existing" >/dev/null; then
        echo "Missing release assets. Review the existing release: $url" >&2
        exit 1
    fi
    exit 0
fi

ref="refs/tags/$TAG"
refs=$(git -c credential.helper= -c 'credential.helper=!gh auth git-credential' \
    ls-remote "$GITHUB_SERVER_URL/$GITHUB_REPOSITORY.git" "$ref" "$ref^{}")
commit=$(awk -v ref="$ref" '$2 == ref {tag=$1} $2 == ref "^{}" {commit=$1}
    END {print commit ? commit : tag}' <<< "$refs")
if [[ "$commit" != "$SOURCE_COMMIT" ]]; then
    echo "Tag $TAG no longer points to the verified commit." >&2
    exit 1
fi

mv pilot.dmg "$name"
flags=(--draft --verify-tag)
if [[ "$TAG" == *-* ]]; then
    flags+=(--prerelease)
fi
run="$GITHUB_SERVER_URL/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID"
if ! url=$(gh release create "$TAG" "$name" \
        --repo "$GITHUB_REPOSITORY" "${flags[@]}" --target "$SOURCE_COMMIT" --title "Pilot $TAG" \
        --notes-file - <<EOF
<!-- Write the release notes here. -->

## Download and installation

- Requires macOS $PILOT_MIN_MACOS or later on Apple Silicon (arm64).
- Download \`$name\` and verify it:

\`\`\`sh
echo "$VERIFIED_SHA256  $name" | shasum -a 256 -c -
\`\`\`
- Open the DMG and copy \`pilot.app\` to Applications.
- Pilot is ad-hoc signed and is not notarized. Gatekeeper may block it on first launch.

## Build details

- Source commit: \`$SOURCE_COMMIT\`
- Tested on macOS $TESTED_MACOS.
- [Build and verification run]($run)
EOF
); then
    printf '\nDraft creation or upload failed. Check [Releases](%s) for a partial draft.\n' \
        "$GITHUB_SERVER_URL/$GITHUB_REPOSITORY/releases" >> "$GITHUB_STEP_SUMMARY"
    exit 1
fi
digest=$(gh api --paginate --slurp "repos/$GITHUB_REPOSITORY/releases" | \
    jq -r --arg tag "$TAG" --arg name "$name" \
        'first(.[][] | select(.tag_name == $tag) | .assets[] | select(.name == $name) | .digest) // empty')
[[ "$digest" == "sha256:$VERIFIED_SHA256" ]] || {
    echo "Release asset digest does not match the verified DMG: $url" >&2
    exit 1
}
printf '\n[Draft release](%s)\n' "$url" >> "$GITHUB_STEP_SUMMARY"

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
