package bpe

import (
	"math"
	"slices"
	"strings"
	"testing"
)

// withBytes returns the tokens of all single bytes, whose IDs are their values, followed by
// tokens, whose IDs start at 256.
func withBytes(tokens ...string) []string {
	all := make([]string, 0, 256+len(tokens))
	for b := range 256 {
		all = append(all, string([]byte{byte(b)}))
	}
	return append(all, tokens...)
}

func newVocabulary(tb testing.TB, tokens ...string) *Vocabulary {
	tb.Helper()
	vocabulary, err := NewVocabulary(withBytes(tokens...))
	if err != nil {
		tb.Fatal(err)
	}
	return vocabulary
}

// The expected IDs match the ones that tiktoken 0.14.0 returns for the same vocabularies.
func TestEncode(t *testing.T) {
	tests := []struct {
		name   string
		tokens []string
		text   string
		want   []int
	}{
		{"empty", nil, "", nil},
		{"bytes", nil, "hé", []int{'h', 0xc3, 0xa9}},
		{"merges", []string{"he", "ll", "hell"}, "hello", []int{258, 'o'}},
		{"lowest ID first", []string{"bc", "ab"}, "abcd", []int{'a', 256, 'd'}},
		{"leftmost first", []string{"aa"}, "aaab", []int{256, 'a', 'b'}},
		{"merge that enables a lower ID", []string{"abc", "bc"}, "abcd", []int{256, 'd'}},
		{"joins that become outdated", []string{"ab", "abc", "bc", "de", "abcde"}, "abcdef", []int{260, 'f'}},
		{"outdated join at the end", []string{"bc", "abc", "ab"}, "xabc", []int{'x', 257}},
		{"separate pieces", []string{"ab", "b c"}, "ab cab", []int{256, ' ', 'c', 256}},
		{"space before a word", []string{" t", "he", " the"}, "the the", []int{'t', 257, 258}},
		{"piece that merges can't reach", []string{"abcd"}, "abcd abcd", []int{256, ' ', 'a', 'b', 'c', 'd'}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := newVocabulary(t, tt.tokens...).Encode(tt.text); !slices.Equal(got, tt.want) {
				t.Errorf("Encode(%q) = %v, want %v", tt.text, got, tt.want)
			}
		})
	}
}

func TestEncodeLongPiece(t *testing.T) {
	const pairs = 1 << 16
	got := newVocabulary(t, "aa", "aaaa").Encode(strings.Repeat("a", 4*pairs))
	if want := slices.Repeat([]int{257}, pairs); !slices.Equal(got, want) {
		t.Errorf("Encode of a long piece returned %d IDs, want %d times 257", len(got), pairs)
	}
}

func TestDecode(t *testing.T) {
	vocabulary := newVocabulary(t, "he", "\xe0\xb8", "\x99!")
	tests := []struct {
		name string
		ids  []int
		want string
	}{
		{"nothing", nil, ""},
		{"tokens", []int{256, 'y'}, "hey"},
		{"character in several tokens", []int{257, 258}, "น!"},
		{"incomplete character", []int{257}, "\xe0\xb8"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := vocabulary.Decode(tt.ids)
			if err != nil || string(got) != tt.want {
				t.Errorf("Decode(%v) = %q, %v, want %q", tt.ids, got, err, tt.want)
			}
		})
	}
}

func TestDecodeUnknownID(t *testing.T) {
	vocabulary := newVocabulary(t, "he")
	for _, id := range []int{-1, 257, math.MaxInt} {
		if got, err := vocabulary.Decode([]int{'a', id}); err == nil {
			t.Errorf("Decode(a, %d) = %q, want an error", id, got)
		}
	}
}

func TestNewVocabularyRejects(t *testing.T) {
	tests := []struct {
		name   string
		tokens []string
	}{
		{"no tokens", nil},
		{"missing byte", append(withBytes()[1:], "he")},
		{"duplicate", withBytes("he", "ll", "he")},
		{"empty token", withBytes("")},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := NewVocabulary(tt.tokens); err == nil {
				t.Errorf("NewVocabulary succeeded, want an error")
			}
		})
	}
}

func TestTokens(t *testing.T) {
	vocabulary := newVocabulary(t, "he", "ll")
	want := withBytes("he", "ll")
	vocabulary.Tokens()[0] = "changed"
	if got := vocabulary.Tokens(); !slices.Equal(got, want) {
		t.Errorf("Tokens() = %q, want %q", got, want)
	}
}

func FuzzEncode(f *testing.F) {
	tokens := []string{"ab", "bc", "abc", "aa", "ca", "aab", "cab", "bcab", " a", "b "}
	vocabulary := newVocabulary(f, tokens...)
	for _, text := range []string{"", "abcabcaab", "aaaaa bca\n", "\xff\xe0 ab"} {
		f.Add(text)
	}
	f.Fuzz(func(t *testing.T, text string) {
		ids := vocabulary.Encode(text)
		if got, err := vocabulary.Decode(ids); err != nil || string(got) != text {
			t.Errorf("Decode(Encode(%q)) = %q, %v, want the text", text, got, err)
		}
		// Without spaces, a run of letters is one piece.
		if strings.Trim(text, "abc") == "" {
			if want := encodeByScanning(withBytes(tokens...), text); !slices.Equal(ids, want) {
				t.Errorf("Encode(%q) = %v, want %v", text, ids, want)
			}
		}
	})
}

// encodeByScanning encodes one piece the slow way: it looks at every pair of neighbors before
// each merge.
func encodeByScanning(tokens []string, piece string) []int {
	if id := slices.Index(tokens, piece); id >= 0 {
		return []int{id}
	}
	parts := strings.Split(piece, "")
	for {
		first, lowest := 0, len(tokens)
		for i := 1; i < len(parts); i++ {
			if id := slices.Index(tokens, parts[i-1]+parts[i]); id >= 0 && id < lowest {
				first, lowest = i-1, id
			}
		}
		if lowest == len(tokens) {
			break
		}
		parts = slices.Replace(parts, first, first+2, tokens[lowest])
	}
	var ids []int
	for _, part := range parts {
		ids = append(ids, slices.Index(tokens, part))
	}
	return ids
}
