# BPE tokenizer

[![CI][ci-badge]][ci]
[![License: MIT][license-badge]](LICENSE)

`bpe-tokenizer` is a command-line tool that learns a vocabulary of tokens from your own
text, and converts text to token IDs and back. It uses [byte-pair encoding][bpe], which is
how GPT models read text, and also works with the vocabulary of GPT-2. It's written in Go
and uses only the standard library.

## Before you begin

Install [Go](https://go.dev/doc/install) 1.27.5 or later on Linux or macOS.

## Get started

To learn a small vocabulary and encode a text with it, do the following:

1.  Install the command:

    ```sh
    go install github.com/thirathawat/bpe-tokenizer@latest
    ```

    Go installs it in `$(go env GOPATH)/bin` unless you set `GOBIN`. Make sure
    that the directory is in your `PATH`.

1.  Create a text to learn from:

    ```sh
    printf 'low low low lower lowest\nnew newer newest wide wider widest\n' > words.txt
    ```

1.  Learn a vocabulary of 270 tokens, which are the 256 single bytes and 14 longer tokens:

    ```sh
    bpe-tokenizer train -size 270 -vocab words.tiktoken words.txt
    ```

1.  Encode a word that isn't in the text:

    ```sh
    echo "slowest" | bpe-tokenizer encode -vocab words.tiktoken
    ```

    The output is the following. Token 257 is `low`, 265 is `st`, and the others are
    single bytes, including the line break at the end:

    ```none
    115 257 101 265 10
    ```

1.  Decode the IDs:

    ```sh
    echo "115 257 101 265 10" | bpe-tokenizer decode -vocab words.tiktoken
    ```

    The output is the following:

    ```none
    slowest
    ```

## Commands

The following table describes the commands. Replace `VOCAB` with the path of a vocabulary
file, and `N` with a number of tokens. If you leave out `FILE`, the command reads standard
input. Put the options before `FILE`.

| Command | Result |
| --- | --- |
| `train -size N -vocab VOCAB [FILE]` | Learns up to `N` tokens from a text, and writes them to `VOCAB`. Replaces the file if it exists |
| `encode -vocab VOCAB [FILE]` | Prints the token IDs of a text, with spaces between them |
| `decode -vocab VOCAB [FILE]` | Prints the text of token IDs that have spaces or line breaks between them |
| `count -vocab VOCAB [FILE]` | Prints the number of tokens in a text |
| `help` | Prints a summary of the commands |

If you decode the IDs of a text with the vocabulary that encoded it, you get the same bytes
back, even if they aren't valid UTF-8.

If a command fails, the tool prints the reason to standard error. The exit status is `2` if
an argument is missing or wrong, and `1` for any other error, such as an unknown token ID.

If training fails, an existing `VOCAB` stays as it was. If you interrupt the tool while it
writes the file, a file named `VOCAB.tmp` can remain. Delete it before you train again.

### Choose a size

`N` includes the 256 single bytes, so it must be at least 256. A larger vocabulary usually
encodes a text in fewer tokens. If every piece of the text becomes a token first, the
vocabulary has fewer than `N` tokens.

## Use the GPT-2 vocabulary

OpenAI publishes the vocabulary of GPT-2 in the repository of its [Whisper][whisper] model.
To count the tokens of a file with it, do the following:

1.  Download the vocabulary:

    ```sh
    curl -fO https://raw.githubusercontent.com/openai/whisper/v20250625/whisper/assets/gpt2.tiktoken
    ```

1.  Count the tokens:

    ```sh
    bpe-tokenizer count -vocab gpt2.tiktoken FILE
    ```

    Replace `FILE` with the path of the file.

Don't use the tool with the vocabularies of other models, such as `cl100k_base` or
`o200k_base`. Those models cut text in other ways, which the vocabulary file doesn't say, so
the token IDs and the count can be wrong without an error.

## Use a vocabulary in Python

Vocabulary files are in the format of the [`tiktoken`][tiktoken] library. Each line has a
token in base64, a space, and the ID of the token. To load one in Python, install `tiktoken`
and run the following code:

```python
import os

import tiktoken
from tiktoken.load import load_tiktoken_bpe

# Without this, tiktoken keeps using its cached copy after you train the vocabulary again.
os.environ["TIKTOKEN_CACHE_DIR"] = ""

encoding = tiktoken.Encoding(
    name="words",
    pat_str=r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}++| ?\p{N}++| ?[^\s\p{L}\p{N}]++|\s++$|\s+(?!\S)|\s""",
    mergeable_ranks=load_tiktoken_bpe("words.tiktoken"),
    special_tokens={},
)
print(encoding.encode("slowest\n"))
```

The output is the following, which is what `bpe-tokenizer` prints for the same text:

```none
[115, 257, 101, 265, 10]
```

The value of `pat_str` is the pattern with which GPT-2 cuts text into pieces.

## How it works

The tool first cuts the text into pieces: words, numbers, and runs of punctuation, usually
with the space before them. Tokens never cross two pieces.

To learn a vocabulary, the tool starts with single bytes. It then finds the two neighboring
tokens that occur together most often, makes a new token of them, and repeats this until the
vocabulary is full. If several pairs are as frequent, it takes the one whose bytes sort
first, so the same text always gives the same vocabulary.

To encode a text, the tool also starts with single bytes, and joins neighbors in the order
in which it learned their tokens.

## Limitations

*   The tool holds its whole input and output in memory.
*   Training is slow for a text with a very long run of only letters, only digits, or only
    punctuation, such as a DNA sequence on one line. Every new token in the run makes the tool
    go through all of it again.
*   Special tokens have no meaning. The tool encodes `<|endoftext|>` like any other text.
*   Letters and numbers that were added to Unicode recently can get other IDs than in
    `tiktoken`, or than from the tool built with another version of Go, because each has its
    own version of Unicode. They still decode to the same text.

## Contribute

To report a bug or suggest a change, [open an issue][issues]. To work on the code, see
[Contribute to BPE tokenizer](CONTRIBUTING.md). To report a vulnerability, follow the
[security policy](SECURITY.md).

BPE tokenizer is an independent project. It isn't affiliated with OpenAI.

## License

This project is available under the [MIT License](LICENSE).

[bpe]: https://en.wikipedia.org/wiki/Byte-pair_encoding
[ci]: https://github.com/thirathawat/bpe-tokenizer/actions/workflows/ci.yml
[ci-badge]: https://github.com/thirathawat/bpe-tokenizer/actions/workflows/ci.yml/badge.svg?branch=main
[issues]: https://github.com/thirathawat/bpe-tokenizer/issues
[license-badge]: https://img.shields.io/badge/license-MIT-blue.svg
[tiktoken]: https://github.com/openai/tiktoken
[whisper]: https://github.com/openai/whisper
