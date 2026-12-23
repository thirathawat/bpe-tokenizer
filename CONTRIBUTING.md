# Contribute to BPE tokenizer

Bug reports, suggestions, and pull requests are welcome. Before you start a
large change, [open an issue][issues] to discuss it.

## Set up the project

1.  Install the following tools on Linux or macOS:

    *   [Go](https://go.dev/doc/install), at the version in [`go.mod`](go.mod)
        or later.
    *   [golangci-lint][golangci-lint], at the version in
        [`ci.yml`](.github/workflows/ci.yml).
    *   `make`. On Linux, also install a C compiler, which the race detector in
        `make test` needs.

1.  Clone the repository:

    ```sh
    git clone https://github.com/thirathawat/bpe-tokenizer.git
    cd bpe-tokenizer
    ```

## Code layout

The following table describes the packages:

| Package | Responsibility |
| --- | --- |
| `main` | Reads the options and the files, and prints the results |
| `internal/bpe` | Learns vocabularies, and encodes and decodes with them |
| `internal/split` | Cuts text into the pieces that are encoded separately |
| `internal/vocabfile` | Converts vocabularies to and from the `.tiktoken` format |

The `bpe` package uses `split` for both training and encoding, so that they always cut a
text the same way. The `split` and `vocabfile` packages don't depend on the others.

## Make a change

1.  Add a test that fails without your change.
1.  Make the change. Use only the standard library.
1.  If the behavior or an option changes, update the [README](README.md).
1.  Run the same checks as CI:

    ```sh
    make test
    make lint
    make vuln
    ```

1.  Open a pull request that explains what changes and why.

If you change how the tool cuts, encodes, or parses its input, also run the fuzz test of
that package for a while. For example, run the following for `internal/bpe`:

```sh
go test -fuzz=FuzzEncode -fuzztime=1m ./internal/bpe
```

The results must stay the same as those of [tiktoken][tiktoken] for the same vocabulary.
CI doesn't compare them, so if you change `internal/split` or `internal/bpe`, compare the
token IDs of a few texts, as in [Use a vocabulary in Python][python].

[golangci-lint]: https://golangci-lint.run/docs/welcome/install/
[issues]: https://github.com/thirathawat/bpe-tokenizer/issues
[python]: README.md#use-a-vocabulary-in-python
[tiktoken]: https://github.com/openai/tiktoken
