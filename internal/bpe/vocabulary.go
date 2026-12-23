// Package bpe implements byte-pair encoding, which represents text as the IDs of tokens. It
// learns the tokens from a text, by joining the neighbors that occur together most often.
package bpe

import (
	"fmt"
	"slices"

	"github.com/thirathawat/bpe-tokenizer/internal/split"
)

// MinSize is the size of the smallest vocabulary, which has only the 256 single bytes.
const MinSize = 256

// Vocabulary encodes text into token IDs, and decodes them. It's safe for concurrent use.
type Vocabulary struct {
	// tokens holds the bytes of each token, by ID.
	tokens []string
	ids    map[string]int
}

// NewVocabulary returns a vocabulary in which the ID of a token is its index in tokens. The IDs
// are also the order in which Encode joins neighbors: it forms the token with the lowest ID
// first. The tokens must be distinct and not empty, and include every single byte so that the
// vocabulary can encode any text.
func NewVocabulary(tokens []string) (*Vocabulary, error) {
	ids := make(map[string]int, len(tokens))
	for id, token := range tokens {
		if token == "" {
			return nil, fmt.Errorf("token %d is empty", id)
		}
		if first, ok := ids[token]; ok {
			return nil, fmt.Errorf("tokens %d and %d are both %q", first, id, token)
		}
		ids[token] = id
	}
	for b := range MinSize {
		if _, ok := ids[string([]byte{byte(b)})]; !ok {
			return nil, fmt.Errorf("no token for byte 0x%02x", b)
		}
	}
	return &Vocabulary{tokens: slices.Clone(tokens), ids: ids}, nil
}

// Encode returns the IDs of the tokens that text consists of.
func (v *Vocabulary) Encode(text string) []int {
	var ids []int
	for piece := range split.Pieces(text) {
		if id, ok := v.ids[piece]; ok {
			ids = append(ids, id)
			continue
		}
		parts := newParts(piece)
		parts.join(v.ids)
		for token := range parts.tokens() {
			ids = append(ids, v.ids[token])
		}
	}
	return ids
}

// Decode returns the bytes of the tokens with the given IDs. A character can span several
// tokens, so the bytes of only some of the IDs of a text might not be valid UTF-8.
func (v *Vocabulary) Decode(ids []int) ([]byte, error) {
	var text []byte
	for _, id := range ids {
		if id < 0 || id >= len(v.tokens) {
			return nil, fmt.Errorf("no token has ID %d", id)
		}
		text = append(text, v.tokens[id]...)
	}
	return text, nil
}

// Tokens returns the tokens in the order of their IDs.
func (v *Vocabulary) Tokens() []string {
	return slices.Clone(v.tokens)
}

// add gives token the next ID. The vocabulary must not have the token yet.
func (v *Vocabulary) add(token string) {
	v.ids[token] = len(v.tokens)
	v.tokens = append(v.tokens, token)
}
