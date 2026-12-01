# CLAUDE.md

Rules for anyone (a person or an assistant) working on this repository.

## Commit author

- Every commit and every squash is authored and committed by `Kai Lark <noreply@heylark.dev>`. No other address, no personal mailbox.
- No `Co-Authored-By` trailer and no «Generated with Claude Code» line in commits or PR descriptions.
- Git history is not rewritten.
- Before committing, `git var GIT_AUTHOR_IDENT GIT_COMMITTER_IDENT` must show exactly that author. The `GIT_AUTHOR_*` / `GIT_COMMITTER_*` environment variables beat `git config`, so they count too.
- Squash a PR locally (`git merge --squash` on a detached `origin/main`, push to `main`, close the PR with the commit hash). The GitHub merge button takes the author address from the account settings, not from this rule.
