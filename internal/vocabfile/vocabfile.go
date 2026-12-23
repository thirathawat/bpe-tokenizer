// Package vocabfile converts vocabularies to and from the .tiktoken file format, which the
// tiktoken library also reads. Each line has a token in base64, a space, and the token's ID.
package vocabfile

import (
	"bytes"
	"encoding/base64"
	"fmt"
	"strconv"
	"strings"
)

// Format returns the content of a file with the given tokens. The ID of a token is its index.
func Format(tokens []string) []byte {
	var data []byte
	for id, token := range tokens {
		data = fmt.Appendf(data, "%s %d\n", base64.StdEncoding.EncodeToString([]byte(token)), id)
	}
	return data
}

// Parse returns the tokens in the content of a file, in the order of their IDs. The IDs must
// count up from 0, as they do in the file of GPT-2.
func Parse(data []byte) ([]string, error) {
	var tokens []string
	for line := range bytes.Lines(data) {
		token, err := parseLine(strings.TrimSuffix(string(line), "\n"), len(tokens))
		if err != nil {
			return nil, fmt.Errorf("line %d: %w", len(tokens)+1, err)
		}
		tokens = append(tokens, token)
	}
	return tokens, nil
}

// parseLine returns the token in a line, which must have the ID wantID.
func parseLine(line string, wantID int) (string, error) {
	encoded, id, ok := strings.Cut(line, " ")
	if !ok {
		return "", fmt.Errorf("%.50q isn't a token and an ID", line)
	}
	if id != strconv.Itoa(wantID) {
		return "", fmt.Errorf("ID is %.50q, want %d", id, wantID)
	}
	token, err := base64.StdEncoding.DecodeString(encoded)
	if err != nil {
		return "", fmt.Errorf("decode token: %w", err)
	}
	// The decoder skips line breaks and ignores unused bits.
	if base64.StdEncoding.EncodeToString(token) != encoded {
		return "", fmt.Errorf("%.50q isn't base64 in its usual form", encoded)
	}
	return string(token), nil
}
