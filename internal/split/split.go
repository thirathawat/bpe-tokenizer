// Package split cuts text into the pieces that GPT-2 tokenizes separately.
package split

import (
	"iter"
	"strings"
	"unicode"
	"unicode/utf8"
)

// Pieces returns the pieces of text in order. Joined together, they are the text, even if it
// isn't valid UTF-8.
//
// A piece is one of the following:
//   - A run of letters, of numbers, or of other characters, with the space before it.
//   - An English contraction in lowercase, such as 's or 'll.
//   - A run of whitespace. If text follows, the run ends before its last character, which is
//     part of the next piece if it's a space, and a piece of its own otherwise.
//
// Go's version of Unicode decides what is a letter or a number. An implementation with another
// version can cut the characters that are new in either one differently.
func Pieces(text string) iter.Seq[string] {
	return func(yield func(string) bool) {
		rest := text
		for rest != "" {
			size := firstPieceSize(rest)
			if !yield(rest[:size]) {
				return
			}
			rest = rest[size:]
		}
	}
}

// firstPieceSize returns the number of bytes in the first piece of text, which can't be empty.
func firstPieceSize(text string) int {
	for _, contraction := range []string{"'s", "'d", "'m", "'t", "'ll", "'ve", "'re"} {
		if strings.HasPrefix(text, contraction) {
			return len(contraction)
		}
	}

	word := strings.TrimPrefix(text, " ")
	if first, size := utf8.DecodeRuneInString(word); size > 0 && classOf(first) != space {
		return len(text) - len(word) + runSize(word, classOf(first))
	}

	spacesSize := runSize(text, space)
	_, lastSize := utf8.DecodeLastRuneInString(text[:spacesSize])
	if spacesSize == len(text) || spacesSize == lastSize {
		return spacesSize
	}
	// The last character is cut off even if it can't join the next piece, as a line break can't.
	return spacesSize - lastSize
}

// class is a kind of character that forms a run.
type class int

const (
	other class = iota
	letter
	number
	space
)

func classOf(char rune) class {
	switch {
	case unicode.IsLetter(char):
		return letter
	case unicode.IsNumber(char):
		return number
	case unicode.IsSpace(char):
		return space
	default:
		return other
	}
}

// runSize returns the number of bytes at the start of text whose characters are all in class c.
func runSize(text string, c class) int {
	for i, char := range text {
		if classOf(char) != c {
			return i
		}
	}
	return len(text)
}
