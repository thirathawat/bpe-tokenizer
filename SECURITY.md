# Security policy

## Supported versions

Security fixes apply to the latest version only.

## Report a vulnerability

Don't open a public issue for a security vulnerability. Instead,
[report it privately on GitHub][report]. In the report, include the following
information:

*   The version that you use.
*   The steps to reproduce the problem.
*   What an attacker can do.

A text, a vocabulary, or a list of token IDs from someone else must not be able to
do the following. Report any way to do so.

*   Crash the tool.
*   Read or change files other than the ones that you name.
*   Make a text decode to other bytes than the ones that you encoded with the same
    vocabulary.

The tool holds its whole input and output in memory, as described in
[Limitations](README.md#limitations). With a vocabulary that has long tokens, a few token
IDs can decode to a very large text. Reports about running out of memory aren't treated as
vulnerabilities.

[report]: https://github.com/thirathawat/bpe-tokenizer/security/advisories/new
