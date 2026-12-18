# Contributing

Thank you for your interest in Chameleon. Bug reports, questions and suggestions are welcome as
[GitHub issues](https://github.com/arnabsanyal/Chameleon/issues).

## How this repository is maintained

This repository is generated from a private development repository by an export script. The script copies the
released files, rewrites machine-specific paths and scans the result for anything that should stay private. It
then commits the result on an `export/*` branch with an `Export-Source:` line naming the development commit.

Because of that, `main` changes only through those export branches:

- A required check (`export-guard`) fails for any pull request that does not come from an `export/*` branch or that
  contains a commit without an `Export-Source:` line.
- `main` cannot be pushed to directly, force-pushed or deleted.

## Proposing a change

Pull requests are still welcome as proposals. They cannot be merged as they are, but if a change is accepted it is
ported into the development repository and arrives in the next export, with credit in the commit message. Please
open an issue first for anything larger than a small fix, so we can agree on the approach.
