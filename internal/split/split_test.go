package split

import (
	"slices"
	"strings"
	"testing"
)

// The expected pieces match the ones that tiktoken 0.14.0 finds with its GPT-2 pattern,
// except for invalid UTF-8, which tiktoken doesn't accept.
func TestPieces(t *testing.T) {
	tests := []struct {
		name string
		text string
		want []string
	}{
		{"empty", "", nil},
		{"words", "Hello world", []string{"Hello", " world"}},
		{"letters and numbers", "abc123 45", []string{"abc", "123", " 45"}},
		{"numbers that aren't digits", "x²3 Ⅷ!", []string{"x", "²3", " Ⅷ", "!"}},
		{"punctuation", "Wait... what?!", []string{"Wait", "...", " what", "?!"}},
		{"contractions", "I'm you're we've he'll she'd it's don't",
			[]string{"I", "'m", " you", "'re", " we", "'ve", " he", "'ll", " she", "'d", " it", "'s", " don", "'t"}},
		{"contraction before letters", "'text 'll", []string{"'t", "ext", " '", "ll"}},
		{"apostrophe before other letters", "'x 'l 'v 'r", []string{"'", "x", " '", "l", " '", "v", " '", "r"}},
		{"uppercase contraction", "DON'T", []string{"DON", "'", "T"}},
		{"second apostrophe", "''s", []string{"''", "s"}},
		{"apostrophe at the end", "dogs'", []string{"dogs", "'"}},
		{"spaces before a word", "a   b", []string{"a", "  ", " b"}},
		{"spaces at the end", "a   ", []string{"a", "   "}},
		{"only a space", " ", []string{" "}},
		{"line break", "a\nb", []string{"a", "\n", "b"}},
		{"line breaks", "a\n\n\tb", []string{"a", "\n\n", "\t", "b"}},
		{"wide space", "a\u3000\u00a0b", []string{"a", "\u3000", "\u00a0", "b"}},
		{"separator that isn't a space", "a\x1cb", []string{"a", "\x1c", "b"}},
		{"Thai", "น้ำ ใจ", []string{"น", "้", "ำ", " ใจ"}},
		{"emoji", "hi 👩‍💻!", []string{"hi", " 👩‍💻!"}},
		{"invalid UTF-8", "a\xff\xe0\xb8 b", []string{"a", "\xff\xe0\xb8", " b"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := slices.Collect(Pieces(tt.text)); !slices.Equal(got, tt.want) {
				t.Errorf("Pieces(%q) = %q, want %q", tt.text, got, tt.want)
			}
		})
	}
}

func TestPiecesStopsWhenCallerDoes(t *testing.T) {
	for piece := range Pieces("one two three") {
		if piece != "one" {
			t.Errorf("first piece = %q, want %q", piece, "one")
		}
		break
	}
}

func FuzzPieces(f *testing.F) {
	for _, text := range []string{"", "it's  2 l8!\n", "น้ำ\u3000", "\xe0\xb8 '", "a \n b"} {
		f.Add(text)
	}
	f.Fuzz(func(t *testing.T, text string) {
		pieces := slices.Collect(Pieces(text))
		if got := strings.Join(pieces, ""); got != text {
			t.Errorf("Pieces(%q) joined = %q, want the text", text, got)
		}
		if slices.Contains(pieces, "") {
			t.Errorf("Pieces(%q) = %q, want no empty piece", text, pieces)
		}
	})
}
